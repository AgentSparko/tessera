//! Native ROCm wave32 Mamba-2 selective state-space recurrence rule.

use tessera_device::{Backend, f32_only, needs};
use tessera_graph::{DimName, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Read, Shape, Step, T,
    Tree, load_key, sites,
};

const DEC_MAX_ROWS: usize = 16;
const SSM128_SMEM: usize = 16_672;
const SSM64_SMEM: usize = 8_480;
const GN_SMALL_GROUPS: usize = 256;

tessera_kernel_registry::knob_table! {
    kernel "rocm_ssm_rows" as SsmTune;
    dec_max_rows = DEC_MAX_ROWS, knob 0..=16;
    one_row = 1, knob 0..=1;
}

mod base {
    use tessera_lower::{Draft, T, Tree};

    tessera_kernel_registry::kernel_base! {
        kernel "ssm";
        abstract {}
        concrete {
            threads: RSM_THREADS = 128;
            one_shift: RSM_ONE_SHIFT = 2, knob 1..=3;
            one_waves: RSM_ONE_WAVES = 0, knob 1..=7, unset;
            dec_waves: RSM_DEC_WAVES = 0, knob 1..=7, unset;
            chunk_waves: RSM_CHUNK_WAVES = 0, knob 1..=7, unset;
            gn_waves: RSM_GN_WAVES = 0, knob 1..=16, unset;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["threads", "one_shift"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        super::propose_ssm(tree, at, port)
            .or_else(|| super::propose_gate_norm(tree, at, port))
            .map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "ssm.cu",
    base = base,
    rule = "rocm_ssm",
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SsmMode {
    One128,
    Dec128,
    Chunk128,
    Chunk64,
}

impl SsmMode {
    fn entry(self) -> &'static str {
        match self {
            Self::One128 => "rocm_ssm_one128",
            Self::Dec128 => "rocm_ssm_dec128",
            Self::Chunk128 => "rocm_ssm_128",
            Self::Chunk64 => "rocm_ssm_64",
        }
    }

    fn group(self, one_shift: usize) -> [usize; 2] {
        match self {
            Self::One128 => [32, (32 >> one_shift) * 4],
            Self::Dec128 => [128, 64],
            Self::Chunk128 | Self::Chunk64 => [128, 32],
        }
    }

    fn smem(self) -> usize {
        match self {
            Self::One128 => 0,
            Self::Dec128 | Self::Chunk128 => SSM128_SMEM,
            Self::Chunk64 => SSM64_SMEM,
        }
    }

    fn needs(self) -> Needs {
        match self {
            Self::One128 => needs(Backend::Rocm, 0, 32),
            Self::Dec128 | Self::Chunk128 => needs(Backend::Rocm, SSM128_SMEM, 128),
            Self::Chunk64 => needs(Backend::Rocm, SSM64_SMEM, 128),
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_ssm_rows",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.head_dim],
    work = ssm_out(&self.site) * self.site.state_dim * 3,
    guess = GUESS * 0.25,
    accepts = ssm_accepts,
    emits = f32_only,
    needs = self.mode.needs(),
    order = Order::PerConfig,
    source = PORT.source(self.tune, self.mode.entry()),
    launches = ssm_launches,
    commit = ssm_commit,
    load = ssm_load,
    load_key = ssm_load_key(self),
    no_spare,
)]
struct RocmSsm {
    site: sites::Ssm,
    keeping: Keeping,
    mode: SsmMode,
    tune: base::Tune,
}

fn ssm_out(s: &sites::Ssm) -> usize {
    s.rows.most() * s.heads * s.head_dim
}

fn ssm_load_key(k: &RocmSsm) -> u64 {
    let s = &k.site;
    load_key((
        k.mode as u8,
        s.seqs,
        s.rows,
        s.heads,
        s.groups,
        s.state_dim,
        s.head_dim,
        k.keeping as u8,
        k.tune,
    ))
}

fn ssm_load(k: &RocmSsm, _: usize) -> Option<Load> {
    let s = &k.site;
    let [threads, cols] = k.mode.group(k.tune.one_shift());
    let vec = if matches!(k.mode, SsmMode::One128 | SsmMode::Dec128) {
        4
    } else {
        2
    };
    let tiles = s.head_dim.div_ceil(cols);
    let rows = s.rows.most().max(1) as f64;
    let active = s.seqs.min(s.rows.most().max(1));
    let launched = if k.mode == SsmMode::One128 { 1 } else { active };
    let state_bytes = (active * s.heads * s.state_dim * s.head_dim * 4) as f64;
    let xo_bytes = rows * (s.heads * s.head_dim * 4) as f64;
    let bc_bytes = rows * (s.groups * s.state_dim * 8 + s.heads * 8) as f64;
    let written = if k.keeping == Keeping::Peeks {
        xo_bytes
    } else {
        state_bytes + xo_bytes
    };
    let i_parts = if k.mode == SsmMode::One128 {
        1usize << k.tune.one_shift()
    } else {
        8
    };
    let trips = (rows / active as f64).max(1.0);
    let loads = (s.state_dim / i_parts) as f64 / trips;
    Some(Load {
        threads: launched * s.heads * tiles * threads,
        group: threads,
        trips,
        trip: Ops {
            float: ((s.state_dim / i_parts) * vec * 3) as f64,
            special: 1.0 / threads as f64,
            loads,
            fresh: 1.0,
            width: (vec * 4) as f64,
            ..Ops::default()
        },
        reads: vec![state_bytes + xo_bytes, bc_bytes],
        written,
        flight: 32.0,
        group_bytes: k.mode.smem() as f64,
    })
}

pub(crate) fn ssm_accepts_form(input: usize, form: &dyn Stored) -> bool {
    match input {
        5 | 6 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

fn ssm_accepts(_: &RocmSsm, input: usize, form: &dyn Stored) -> bool {
    ssm_accepts_form(input, form)
}

pub(crate) fn ssm_launch(
    s: &sites::Ssm,
    keeping: Keeping,
    step: &Step,
    blocks: usize,
    threads: usize,
) -> Vec<Launch> {
    let mut args = Vec::with_capacity(16);
    for idx in 0..8 {
        args.push(step.read(idx));
    }
    args.push(step.out());
    args.push(keeping.keep(step));
    for count in [s.seqs, s.heads, s.groups, s.head_dim] {
        args.push(Arg::count(count));
    }
    args.push(Arg::size(keeping.rows(s.rows)));
    args.push(Arg::count(usize::from(keeping != Keeping::Peeks)));
    vec![Launch {
        args,
        shape: Shape::grid((blocks, 1), threads),
    }]
}

fn ssm_launches(k: &RocmSsm, step: &Step) -> Vec<Launch> {
    let s = &k.site;
    let [threads, cols] = k.mode.group(k.tune.one_shift());
    let launched = if k.mode == SsmMode::One128 { 1 } else { s.seqs };
    let blocks = launched * s.heads * s.head_dim.div_ceil(cols);
    ssm_launch(s, k.keeping, step, blocks, threads)
}

fn ssm_commit(k: &RocmSsm) -> Option<KernelRef> {
    k.keeping.twin(|keeping| RocmSsm { keeping, ..*k })
}

fn pick_mode(s: &sites::Ssm, dec_max: usize, one_row: usize) -> Option<SsmMode> {
    if dec_max > DEC_MAX_ROWS {
        return None;
    }
    let one = one_row == 1 && s.rows.most() == 1 && dec_max >= 1;
    match s.state_dim {
        128 if one && s.head_dim.is_multiple_of(16) => Some(SsmMode::One128),
        128 if s.rows.most() <= dec_max && s.head_dim.is_multiple_of(16) => Some(SsmMode::Dec128),
        128 => Some(SsmMode::Chunk128),
        64 => Some(SsmMode::Chunk64),
        _ => None,
    }
}

pub(crate) fn match_ssm_site(tree: &Tree, at: T) -> Option<(sites::Ssm, [Read; 8])> {
    let s: sites::Ssm = tree.site(at)?;
    if s.head_dim == 0
        || !s.head_dim.is_multiple_of(8)
        || s.groups == 0
        || !s.heads.is_multiple_of(s.groups)
    {
        return None;
    }
    let (idx, [slots, positions]) = s.state?;
    if tree.node(at).form.name() != "f32"
        || s.reads.iter().any(|&r| tree.node(r).form.name() != "f32")
    {
        return None;
    }
    let reads = [
        Read::Node(s.reads[0]),
        Read::Node(s.reads[1]),
        Read::Node(s.reads[2]),
        Read::Node(s.reads[3]),
        Read::Node(s.reads[4]),
        Read::Node(slots),
        Read::Node(positions),
        Read::Kept(idx),
    ];
    Some((s, reads))
}

fn propose_ssm(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let (s, reads) = match_ssm_site(tree, at)?;
    let target = Target {
        rows: tree.size(DimName::Rows).unwrap_or(s.rows.most() as u64),
        chip: &tree.chip,
    };
    let st = SsmTune::at(&tree.knobs, target);
    let mode = pick_mode(&s, st.dec_max_rows(), st.one_row())?;
    let kernel = RocmSsm {
        site: s,
        keeping: tree.keeping(),
        mode,
        tune: port.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(kernel, reads, ssm_out(&s))])
}

/// Zero-SMEM wave32 fused grouped norm-after-gate with optional D skip.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_ssm_gate_norm",
    sizes = [self.spec.rows, self.spec.groups, self.spec.width, usize::from(self.spec.has_d)],
    work = self.spec.elem_count(),
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    accepts = self.spec.accepts(input, form),
    emits = f32_only,
    needs = needs(Backend::Rocm, 0, self.warps * 32),
    source = PORT.source(self.tune, if self.warps == 1 { "rocm_ssm_gn_w1" } else { "rocm_ssm_gn_w4" }),
    launches = vec![self.spec.launch(step, self.warps)],
    load = Some(self.spec.load(self.warps)),
    load_key = load_key((self.spec.load_key_bits(self.warps), self.tune)),
)]
struct RocmSsmGateNorm {
    spec: tessera_composites::gate_norm::PostGateNorm,
    warps: usize,
    tune: base::Tune,
}

fn propose_gate_norm(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let spec: tessera_composites::gate_norm::PostGateNorm = tree.site(at)?;
    let warps = if spec.groups_total() <= GN_SMALL_GROUPS {
        1
    } else {
        4
    };
    let target = Target {
        rows: tree.size(DimName::Rows).unwrap_or(spec.rows as u64),
        chip: &tree.chip,
    };
    let kernel = RocmSsmGateNorm {
        spec,
        warps,
        tune: port.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(
        kernel,
        spec.read_slice().iter().copied(),
        spec.elem_count(),
    )])
}
