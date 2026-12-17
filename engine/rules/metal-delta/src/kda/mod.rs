//! Native Metal vector-decay KDA recurrence kernel.

use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Backend, Draft, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Read, Shape, Source,
    Step, T, Tree, load_key, plan_target, sites,
};

const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = concat!(
    include_str!("../slot_chunk.metal"),
    include_str!("kda_metal.metal"),
);
/// Low default guess so Metal prefers native KDA recurrence.
const GUESS: f64 = 1.0e-13;

tessera_kernel_registry::knob_table! {
    kernel "kda_metal";
    v_split, knob 1..=8, dynamic;
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn io_match(bf16: bool, form: &dyn Stored) -> bool {
    form.name() == if bf16 { "bf16" } else { "f32" }
}

fn default_v_split(d: &sites::Delta) -> usize {
    let want = if d.seqs.saturating_mul(d.heads) <= 64 {
        2
    } else {
        1
    };
    want.min(d.width.div_ceil(8).max(1))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "kda_metal_rows",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS,
    accepts = kda_accepts,
    emits = kda_emits,
    needs = kda_needs(self),
    order = Order::PerConfig,
    source = Source::metal(SOURCE, self.entry),
    launches = kda_launches,
    commit = kda_commit,
    load = kda_load,
    load_key = load_key((
        self.site.seqs,
        self.site.rows,
        self.site.heads,
        self.site.kv_heads,
        self.site.key_width,
        self.site.width,
        self.keeping as u8,
        self.bf16_mask,
        self.threads,
        self.j_tiles,
    )),
    no_spare,
)]
struct MetalKdaRows {
    site: sites::Delta,
    keeping: Keeping,
    bf16_mask: u32,
    entry: &'static str,
    threads: usize,
    j_tiles: usize,
}

fn kda_accepts(k: &MetalKdaRows, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => io_match(((k.bf16_mask >> input) & 1) != 0, form),
        5 | 6 => !form.narrow(),
        7 => form.name() == "f32",
        _ => false,
    }
}

fn kda_emits(k: &MetalKdaRows, form: &dyn Stored) -> bool {
    io_match(((k.bf16_mask >> 5) & 1) != 0, form)
}

fn kda_needs(k: &MetalKdaRows) -> Needs {
    let smem = (3 * 16 * k.site.key_width + 68) * 4;
    Needs::metal(k.threads, smem)
}

fn kda_commit(k: &MetalKdaRows) -> Option<KernelRef> {
    k.keeping.twin(|keeping| MetalKdaRows { keeping, ..*k })
}

fn kda_load(k: &MetalKdaRows, _: usize) -> Option<Load> {
    let d = &k.site;
    let b = |i: u32| if ((k.bf16_mask >> i) & 1) != 0 { 2 } else { 4 };
    let active = d.seqs.min(d.rows.most().max(1));
    let state_bytes = (active * d.heads * d.key_width * d.width * 4) as f64;
    let rows = d.rows.most().max(1) as f64;
    let qkd_bytes = rows
        * (d.kv_heads * d.key_width * (b(0) + b(1)) + d.heads * d.key_width * b(3)) as f64
        * k.j_tiles as f64;
    Some(Load {
        threads: d.seqs * d.heads * k.j_tiles * k.threads,
        group: k.threads,
        trips: rows,
        trip: Ops {
            float: d.key_width as f64,
            special: (d.key_width as f64) / (k.threads as f64),
            ..Ops::default()
        },
        reads: vec![state_bytes + rows * (d.heads * d.width * b(2)) as f64 + qkd_bytes],
        written: state_bytes + rows * (d.heads * d.width * b(5)) as f64,
        flight: 32.0,
        ..Load::default()
    })
}

fn kda_launches(k: &MetalKdaRows, step: &Step) -> Vec<Launch> {
    let d = &k.site;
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
        Arg::count(usize::from(k.keeping != Keeping::Peeks)),
        Arg::count(k.bf16_mask as usize),
    ]);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: (d.seqs * d.heads * k.j_tiles).max(1),
            down: 1,
            threads: k.threads,
        },
    }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Delta = tree.site(at)?;
    if !site.vector_decay || site.householder != 1 {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    if !matches!(site.key_width, 64 | 128)
        || !site.width.is_multiple_of(4)
        || site.width == 0
        || site.kv_heads == 0
    {
        return None;
    }
    let mut bf16_mask = 0u32;
    for (i, &r) in site.reads.iter().enumerate() {
        if plain_bf16(tree.node(r).form)? {
            bf16_mask |= 1u32 << i;
        }
    }
    if plain_bf16(writable(tree.node(at).form))? {
        bf16_mask |= 1u32 << 5;
    }
    let tune = Tune::at(&tree.knobs, plan_target(tree, site.rows.most()));
    let v_split = tune.v_split(|| default_v_split(&site)).clamp(1, 8);
    let v_cols = site.width.div_ceil(v_split);
    let sgs = v_cols.div_ceil(8).clamp(1, 8);
    let threads = sgs * 32;
    let j_tiles = site.width.div_ceil(sgs * 8).max(1);
    let entry = if site.key_width == 128 {
        "kda_rows_128"
    } else {
        "kda_rows_64"
    };
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let kernel = MetalKdaRows {
        site,
        keeping: tree.keeping(),
        bf16_mask,
        entry,
        threads,
        j_tiles,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

tessera_lower::rule!("kda_metal", propose, lacks = LACKS);
