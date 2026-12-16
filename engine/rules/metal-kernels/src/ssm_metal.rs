//! Native Metal Mamba-2 selective state-space decode and scan rule.

mod mode;

use self::mode::{DEC_MAX_ROWS, Mode, pick_mode};
use tessera_graph::Order;
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Read, Shape, Step, T,
    Tree, load_key, plan_target, sites,
};

crate::metal_module! {
    kernel = "ssm_metal",
    file = "ssm_metal.metal",
    rule = "metal_ssm",
    check = propose,
    define = threads: MSM_SCAN_THREADS = 128,
}

tessera_kernel_registry::knob_table! {
    kernel "metal_ssm_rows" as MetalSsmTune;
    dec_max_rows = DEC_MAX_ROWS, knob 0..=16;
    one_row = 1, knob 0..=1;
    one_shift = 3, knob 1..=3;
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_ssm_rows",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.head_dim],
    work = out_elems(&self.site) * self.site.state_dim * 3,
    guess = GUESS * 0.25,
    accepts = accepts,
    emits = form.name() == F32_FORM.name(),
    needs = Needs::metal(self.mode.threads(), self.mode.tg_bytes()),
    order = Order::PerConfig,
    source = PORT.source(self.tune, self.mode.entry()),
    launches = launches,
    commit = commit,
    load = load,
    load_key = key(self),
    no_spare,
)]
struct MetalSsm {
    site: sites::Ssm,
    keeping: Keeping,
    mode: Mode,
    tune: base::Tune,
}

fn out_elems(s: &sites::Ssm) -> usize {
    s.rows.most() * s.heads * s.head_dim
}

fn key(k: &MetalSsm) -> u64 {
    let s = &k.site;
    load_key((
        (k.mode.tag(), k.keeping as u8, k.tune),
        (s.seqs, s.rows, s.heads, s.groups, s.state_dim, s.head_dim),
    ))
}

fn accepts(_: &MetalSsm, input: usize, form: &dyn Stored) -> bool {
    match input {
        5 | 6 => !form.narrow(),
        _ => form.name() == F32_FORM.name(),
    }
}

fn load(k: &MetalSsm, _: usize) -> Option<Load> {
    let s = &k.site;
    let threads = k.mode.threads();
    let cols = k.mode.tile_cols();
    let vec_w = match k.mode {
        Mode::One128(_) | Mode::Dec128 => 4,
        Mode::Scan128 | Mode::Scan64 => 2,
    };
    let tiles = s.head_dim.div_ceil(cols);
    let rows = s.rows.most().max(1);
    let active = s.seqs.min(rows);
    let launched = match k.mode {
        Mode::One128(_) => 1,
        _ => active,
    };
    let state_b = (active * s.heads * s.state_dim * s.head_dim * 4) as f64;
    let xo_b = (rows * s.heads * s.head_dim * 4) as f64;
    let bc_b = (rows * (s.groups * s.state_dim * 8 + s.heads * 8)) as f64;
    let written = if k.keeping == Keeping::Peeks {
        xo_b
    } else {
        state_b + xo_b
    };
    let i_parts = match k.mode {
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
        group_bytes: k.mode.tg_bytes() as f64,
    })
}

fn launches(k: &MetalSsm, step: &Step) -> Vec<Launch> {
    let s = &k.site;
    let threads = k.mode.threads();
    let cols = k.mode.tile_cols();
    let launched = match k.mode {
        Mode::One128(_) => 1,
        _ => s.seqs,
    };
    let across = launched * s.heads * s.head_dim.div_ceil(cols);
    let mut args = Vec::with_capacity(16);
    for i in 0..8 {
        args.push(step.read(i));
    }
    args.push(step.out());
    args.push(k.keeping.keep(step));
    for c in [s.seqs, s.heads, s.groups, s.head_dim] {
        args.push(Arg::count(c));
    }
    args.push(Arg::size(k.keeping.rows(s.rows)));
    args.push(Arg::count(usize::from(k.keeping != Keeping::Peeks)));
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down: 1,
            threads,
        },
    }]
}

fn commit(k: &MetalSsm) -> Option<KernelRef> {
    k.keeping.twin(|keeping| MetalSsm { keeping, ..*k })
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let site: sites::Ssm = tree.site(at)?;
    if site.head_dim == 0
        || !site.head_dim.is_multiple_of(8)
        || site.groups == 0
        || !site.heads.is_multiple_of(site.groups)
    {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    if tree.node(at).form.name() != F32_FORM.name()
        || site
            .reads
            .iter()
            .any(|&r| tree.node(r).form.name() != F32_FORM.name())
    {
        return None;
    }
    let target = plan_target(tree, site.rows.most());
    let knobs = MetalSsmTune::at(&tree.knobs, target);
    let mode = pick_mode(
        &site,
        knobs.dec_max_rows(),
        knobs.one_row(),
        knobs.one_shift(),
    )?;
    let reads = [
        Read::Node(site.reads[0]),
        Read::Node(site.reads[1]),
        Read::Node(site.reads[2]),
        Read::Node(site.reads[3]),
        Read::Node(site.reads[4]),
        Read::Node(slots),
        Read::Node(positions),
        Read::Kept(idx),
    ];
    let kernel = MetalSsm {
        site,
        keeping: tree.keeping(),
        mode,
        tune: port.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(kernel, reads, out_elems(&site))])
}
