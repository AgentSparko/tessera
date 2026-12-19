//! Shared Mamba-2 selective state-space mode, site matching, and kernel impl.

use std::fmt;
use std::hash::Hash;
use tessera_graph::Order;
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Read, Shape, Source,
    Step, T, Tree, load_key, plan_target, sites,
};

pub const DEC_MAX_ROWS: usize = 16;

/// Dispatch mode for row-batched SSM state-space kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    One128(u8),
    Dec128,
    Scan128,
    Scan64,
}

impl Mode {
    pub fn pick(s: &sites::Ssm, dec_max: usize, one_row: usize, one_shift: usize) -> Option<Self> {
        if dec_max > DEC_MAX_ROWS {
            return None;
        }
        let one = one_row == 1 && s.rows.most() == 1 && dec_max >= 1;
        match s.state_dim {
            128 if one && s.head_dim.is_multiple_of(16) => Some(Self::One128(one_shift as u8)),
            128 if s.rows.most() <= dec_max && s.head_dim.is_multiple_of(16) => Some(Self::Dec128),
            128 => Some(Self::Scan128),
            64 => Some(Self::Scan64),
            _ => None,
        }
    }

    pub fn threads(self) -> usize {
        match self {
            Self::One128(_) => 32,
            Self::Dec128 | Self::Scan128 | Self::Scan64 => 128,
        }
    }

    pub fn tile_cols(self) -> usize {
        match self {
            Self::One128(sh) => (32 >> sh) * 4,
            Self::Dec128 => 64,
            Self::Scan128 | Self::Scan64 => 32,
        }
    }

    pub fn tag(self) -> u8 {
        match self {
            Self::One128(sh) => sh,
            Self::Dec128 => 8,
            Self::Scan128 => 9,
            Self::Scan64 => 10,
        }
    }
}

/// Backend hooks for row-batched SSM kernels.
pub trait SsmBackend: Copy + fmt::Debug + Hash + Send + Sync + 'static {
    const NAME: &'static str;
    const SMEM_128: usize;
    const SMEM_64: usize;

    fn smem(mode: Mode) -> usize {
        match mode {
            Mode::One128(_) => 0,
            Mode::Dec128 | Mode::Scan128 => Self::SMEM_128,
            Mode::Scan64 => Self::SMEM_64,
        }
    }

    fn needs(mode: Mode) -> Needs;
    fn source(self, mode: Mode) -> Source;
}

/// Proposes a row-batched SSM kernel using backend-specific tuning and target.
pub fn propose<B: SsmBackend>(
    tree: &Tree,
    at: T,
    pick: impl FnOnce(&sites::Ssm, Target<'_>) -> Option<(Mode, B)>,
) -> Option<Vec<Draft>> {
    let (site, reads) = match_site(tree, at)?;
    let target = plan_target(tree, site.rows.most());
    let (mode, backend) = pick(&site, target)?;
    let kernel = SsmRows {
        site,
        keeping: tree.keeping(),
        mode,
        backend,
    };
    Some(vec![Draft::new(kernel, reads, out_elems(&site))])
}

/// Row-batched SSM recurrence kernel shared across backends.
#[derive(Clone, Copy, Debug)]
struct SsmRows<B: SsmBackend> {
    site: sites::Ssm,
    keeping: Keeping,
    mode: Mode,
    backend: B,
}

impl<B: SsmBackend> Kernel for SsmRows<B> {
    fn name(&self) -> &'static str {
        B::NAME
    }

    fn sizes(&self) -> Vec<usize> {
        let s = &self.site;
        vec![s.seqs, s.rows.most(), s.heads, s.head_dim]
    }

    fn work(&self, _: usize) -> f64 {
        (out_elems(&self.site) * self.site.state_dim * 3) as f64
    }

    fn guess(&self) -> f64 {
        GUESS * 0.25
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        accepts_form(input, form)
    }

    fn emits(&self, form: &dyn Stored) -> bool {
        form.name() == F32_FORM.name()
    }

    fn needs(&self) -> Needs {
        B::needs(self.mode)
    }

    fn order(&self) -> Order {
        Order::PerConfig
    }

    fn source(&self) -> Source {
        self.backend.source(self.mode)
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        let s = &self.site;
        let threads = self.mode.threads();
        let cols = self.mode.tile_cols();
        let launched = match self.mode {
            Mode::One128(_) => 1,
            _ => s.seqs,
        };
        let blocks = launched * s.heads * s.head_dim.div_ceil(cols);
        launch_with(s, self.keeping, step, blocks, threads)
    }

    fn commit(&self) -> Option<KernelRef> {
        self.keeping.twin(|keeping| Self { keeping, ..*self })
    }

    fn load(&self, _: usize) -> Option<Load> {
        let s = &self.site;
        let threads = self.mode.threads();
        let cols = self.mode.tile_cols();
        let vec_w = match self.mode {
            Mode::One128(_) | Mode::Dec128 => 4,
            Mode::Scan128 | Mode::Scan64 => 2,
        };
        let tiles = s.head_dim.div_ceil(cols);
        let rows = s.rows.most().max(1);
        let active = s.seqs.min(rows);
        let launched = match self.mode {
            Mode::One128(_) => 1,
            _ => active,
        };
        let state_b = (active * s.heads * s.state_dim * s.head_dim * 4) as f64;
        let xo_b = (rows * s.heads * s.head_dim * 4) as f64;
        let bc_b = (rows * (s.groups * s.state_dim * 8 + s.heads * 8)) as f64;
        let written = if self.keeping == Keeping::Peeks {
            xo_b
        } else {
            state_b + xo_b
        };
        let i_parts = match self.mode {
            Mode::One128(sh) => 1usize << sh,
            _ => 8,
        };
        let trips = (rows as f64 / active as f64).max(1.0);
        Some(Load {
            threads: launched * s.heads * tiles * threads,
            group: threads,
            trips,
            trip: Ops {
                float: ((s.state_dim / i_parts) * vec_w * 3) as f64,
                special: 1.0 / threads as f64,
                loads: (s.state_dim / i_parts) as f64 / trips,
                fresh: 1.0,
                width: (vec_w * 4) as f64,
                ..Ops::default()
            },
            reads: vec![state_b + xo_b, bc_b],
            written,
            flight: 32.0,
            group_bytes: B::smem(self.mode) as f64,
        })
    }

    fn load_key(&self) -> Option<u64> {
        let s = &self.site;
        Some(load_key((
            (self.mode.tag(), self.keeping as u8, self.backend),
            (s.seqs, s.rows, s.heads, s.groups, s.state_dim, s.head_dim),
        )))
    }

    fn no_spare(&self) -> bool {
        true
    }
}

pub fn out_elems(s: &sites::Ssm) -> usize {
    s.rows.most() * s.heads * s.head_dim
}

pub fn accepts_form(input: usize, form: &dyn Stored) -> bool {
    match input {
        5 | 6 => !form.narrow(),
        _ => form.name() == F32_FORM.name(),
    }
}

pub fn launch_with(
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

pub fn match_site(tree: &Tree, at: T) -> Option<(sites::Ssm, [Read; 8])> {
    let s: sites::Ssm = tree.site(at)?;
    if s.head_dim == 0
        || !s.head_dim.is_multiple_of(8)
        || s.groups == 0
        || !s.heads.is_multiple_of(s.groups)
    {
        return None;
    }
    let (idx, [slots, positions]) = s.state?;
    if tree.node(at).form.name() != F32_FORM.name()
        || s.reads
            .iter()
            .any(|&r| tree.node(r).form.name() != F32_FORM.name())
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
