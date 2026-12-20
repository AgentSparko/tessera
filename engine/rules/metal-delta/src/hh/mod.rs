//! Native Metal multi-Householder Gated DeltaProduct rules.

use crate::{io_match, plain_bf16};
use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Backend, Draft, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source, Step, T,
    Tree, load_key, plan_target, sites,
};

const LACKS: &[Backend] = Backend::Metal.others();
const REC_SOURCE: &str = concat!(
    include_str!("../slot_chunk.metal"),
    include_str!("hh_metal.metal")
);
/// Low default guess so Metal prefers native Householder recurrence.
const GUESS: f64 = 1.0e-13;
const ONE_THREADS: usize = 128;
const ONE_SMEM: usize = 512;
const REC_SMEM: usize = 256;
const V1_THREADS: usize = 256;
const V1_WIDE_THREADS: usize = 128;
/// Must match `MDH_V1_STEPS` in `hh_metal.metal`.
const V1_STEPS: usize = 18;
/// `MdhV1Smem` bytes for `V1_STEPS` staged steps (`< 16 KB`).
const V1_SMEM: usize = 14_336;

tessera_lower::knob_table! {
    kernel "delta_hh_metal";
    rec_v1 = 1, knob 0..=1;
    dec_sgs = 4, knob 1..=8;
    one_row = 1, knob 0..=1;
    v1_wide_max = 0, knob 0..=65536;
    v1_wide_max = 63, chip "applegpu_g17d";
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HhMode {
    One128,
    One64,
    RecV1,
    RecV1Wide,
    Rec128,
    Rec64,
}

impl HhMode {
    fn entry(self) -> &'static str {
        match self {
            Self::One128 => "mdh_one_128",
            Self::One64 => "mdh_one_64",
            Self::RecV1 => "mdh_rec_v1_128",
            Self::RecV1Wide => "mdh_rec_w16_128",
            Self::Rec128 => "mdh_rec_128",
            Self::Rec64 => "mdh_rec_64",
        }
    }

    fn threads(self, dec_sgs: usize) -> usize {
        match self {
            Self::One128 | Self::One64 => ONE_THREADS,
            Self::RecV1 => V1_THREADS,
            Self::RecV1Wide => V1_WIDE_THREADS,
            Self::Rec128 | Self::Rec64 => dec_sgs * 32,
        }
    }

    fn v_tile(self, dec_sgs: usize) -> usize {
        match self {
            Self::One128 | Self::One64 | Self::RecV1Wide => 16,
            Self::RecV1 => 8,
            Self::Rec128 | Self::Rec64 => dec_sgs * 4,
        }
    }

    fn smem(self) -> usize {
        match self {
            Self::One128 | Self::One64 => ONE_SMEM,
            Self::RecV1 | Self::RecV1Wide => V1_SMEM,
            Self::Rec128 | Self::Rec64 => REC_SMEM,
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "delta_hh_metal_rows",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * self.site.householder * 4,
    guess = GUESS,
    accepts = hh_accepts,
    emits = hh_emits,
    needs = hh_needs(self),
    order = Order::PerConfig,
    source = hh_source(self),
    launches = hh_launches,
    commit = hh_commit,
    load_key = hh_key(self),
    no_spare,
)]
struct MetalDeltaHh {
    site: sites::Delta,
    keeping: Keeping,
    mode: HhMode,
    io_flags: u8,
    dec_sgs: usize,
}

fn hh_key(k: &MetalDeltaHh) -> u64 {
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
        k.dec_sgs,
    ))
}

fn hh_accepts(k: &MetalDeltaHh, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => io_match(((k.io_flags >> input) & 1) != 0, form),
        5 | 6 => !form.narrow(),
        7 => form.name() == "f32",
        _ => false,
    }
}

fn hh_emits(k: &MetalDeltaHh, form: &dyn Stored) -> bool {
    io_match(((k.io_flags >> 5) & 1) != 0, form)
}

fn hh_needs(k: &MetalDeltaHh) -> Needs {
    Needs::metal(k.mode.threads(k.dec_sgs), k.mode.smem())
}

fn hh_source(k: &MetalDeltaHh) -> Source {
    Source::metal(REC_SOURCE, k.mode.entry())
}

fn hh_commit(k: &MetalDeltaHh) -> Option<KernelRef> {
    k.keeping.twin(|keeping| MetalDeltaHh { keeping, ..*k })
}

fn hh_launches(k: &MetalDeltaHh, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let active_slots = d.rows.most().min(d.seqs);
    let packed = active_slots < d.seqs;
    let skip_out = k.keeping == Keeping::Commits;
    let store = usize::from(k.keeping != Keeping::Peeks)
        | (usize::from(k.io_flags) << 1)
        | (usize::from(skip_out) << 7)
        | (usize::from(packed) << 8)
        | (d.householder << 9);
    let mut args: Vec<Arg> = (0..8).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        k.keeping.keep(step),
        Arg::value(&d.scale),
        Arg::count(d.seqs),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(d.width),
        Arg::size(k.keeping.rows(d.rows)),
        Arg::count(store),
    ]);
    let cols = k.mode.v_tile(k.dec_sgs);
    let across = (active_slots * d.heads * d.width.div_ceil(cols)).max(1);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down: 1,
            threads: k.mode.threads(k.dec_sgs),
        },
    }]
}

fn pick_mode(site: &sites::Delta, tune: Tune) -> HhMode {
    let one = tune.one_row() == 1 && site.rows.most() == 1;
    if !one && site.key_width == 128 && site.householder <= V1_STEPS && tune.rec_v1() != 0 {
        return if site.rows.most() <= tune.v1_wide_max() {
            HhMode::RecV1Wide
        } else {
            HhMode::RecV1
        };
    }
    match (site.key_width, one) {
        (128, true) => HhMode::One128,
        (64, true) => HhMode::One64,
        (128, false) => HhMode::Rec128,
        _ => HhMode::Rec64,
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Delta = tree.site(at)?;
    if site.vector_decay || site.householder <= 1 || site.householder > (u32::MAX >> 9) as usize {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    if !matches!(site.key_width, 64 | 128)
        || site.width == 0
        || !site.width.is_multiple_of(4)
        || site.kv_heads == 0
        || !site.heads.is_multiple_of(site.kv_heads)
    {
        return None;
    }
    let mut io_flags = u8::from(plain_bf16(writable(tree.node(at).form))?) << 5;
    for (i, &r) in site.reads.iter().enumerate() {
        io_flags |= u8::from(plain_bf16(tree.node(r).form)?) << i;
    }
    let tune = Tune::at(&tree.knobs, plan_target(tree, site.rows.most()));
    let max_sgs = site.width.div_ceil(4).clamp(1, 8);
    let dec_sgs = tune.dec_sgs().clamp(1, max_sgs);
    let mode = pick_mode(&site, tune);
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let kernel = MetalDeltaHh {
        site,
        keeping: tree.keeping(),
        mode,
        io_flags,
        dec_sgs,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

tessera_lower::rule!("delta_hh_metal", propose, lacks = LACKS);
