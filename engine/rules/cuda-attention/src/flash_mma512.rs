//! Split-D tensor-core whole-sequence attention for D=512.

use super::{LOCAL, io_match};
use tessera_device::{Backend, cuda_prefixed, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Attn, ByBackend, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Tree, sites,
};

const ENTRY: &str = "tessera_flash_mma512";
const WIDTH: usize = 512;
const BQ: usize = 32;
const BK: usize = 16;
const THREADS: usize = 256;
/// K tile (16KB), V tile (16KB), and score reduction (8KB).
const SMEM: usize = 40_960;

tessera_device::device_module!(
    flash512_text = Cuda("flash_mma512.cu", include_str!("flash_mma512.cu"), LOCAL)
);

tessera_registry::knob_table! {
    kernel "flash_mma512" as Flash512MmaTune;
    min_blocks, knob 1..=2, unset;
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "flash_mma512",
    sizes = self.a.sizes(),
    work = self.a.seqs * self.a.heads * self.a.queries * self.a.seen() * WIDTH,
    accepts = fm512_accepts,
    emits = fm512_emits,
    needs = fm512_needs(self),
    order = Order::PerConfig,
    source = fm512_source(self),
    launches = fm512_launches,
    load = fm512_load,
    load_key = tessera_lower::load_key((
        self.a.load_key(), self.scale.to_bits(), self.min_blocks, self.y_bf16
    )),
    unproven,
)]
struct FlashMma512 {
    a: Attn,
    scale: f32,
    min_blocks: Option<u32>,
    y_bf16: bool,
}

fn fm512_accepts(_: &FlashMma512, input: usize, form: &dyn Stored) -> bool {
    input > 2 || form.name() == "bf16"
}

fn fm512_emits(k: &FlashMma512, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn fm512_needs(_: &FlashMma512) -> Needs {
    Needs {
        dynamic_shared: SMEM,
        bf16_tile: true,
        ..needs(Backend::Cuda, 0, THREADS)
    }
}

fn fm512_source(k: &FlashMma512) -> Source {
    let defs: Vec<(&'static str, usize)> = k
        .min_blocks
        .map(|v| ("FLASH512_MIN_BLOCKS", v as usize))
        .into_iter()
        .collect();
    let text = cuda_prefixed(flash512_text(), io_defs(defs, false, k.y_bf16, false));
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry: ENTRY,
    }
}

fn fm512_groups(k: &FlashMma512) -> usize {
    k.a.queries.div_ceil(BQ)
}

fn fm512_load(k: &FlashMma512, len: usize) -> Option<Load> {
    let a = &k.a;
    let blocks = fm512_groups(k) * a.heads * a.seqs;
    let keys = a.seen() as f64;
    let side = (a.kv_heads * WIDTH) as f64;
    let sweeps = fm512_groups(k) as f64;
    let bytes = 2.0 * 2.0 * keys * side * sweeps * a.seqs as f64;
    let per_t = |v: f64| v / THREADS as f64;
    Some(Load {
        threads: blocks * THREADS,
        group: THREADS,
        group_bytes: SMEM as f64,
        trips: (keys / BK as f64).ceil().max(1.0),
        trip: Ops {
            bf16_flops: per_t((4 * BQ * BK * WIDTH) as f64),
            special: per_t((BQ * BK) as f64),
            float: per_t((3 * BQ * BK) as f64),
            loads: 8.0,
            ..Ops::default()
        },
        reads: vec![2.0 * len as f64, bytes / 2.0, bytes / 2.0],
        written: (if k.y_bf16 { 2 } else { 4 } * len) as f64,
        flight: 16.0,
    })
}

fn fm512_launches(k: &FlashMma512, step: &Step) -> Vec<Launch> {
    let a = &k.a;
    let buffers = [step.read(0), step.read(1), step.read(2), step.out()];
    let args = buffers
        .into_iter()
        .chain([Arg::value(&k.scale)])
        .chain(a.args())
        .chain(a.reach())
        .collect();
    let shape = Shape::Grid {
        across: fm512_groups(k),
        down: a.heads * a.seqs,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

/// Whole 16-bit D=512 sequences on tensor cores.
fn check(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let site = tree
        .site::<sites::Attend>(at)
        .filter(|s| s.packed.is_none() && s.rows.is_none())?;
    let a = site.sizes;
    if a.width != WIDTH {
        return None;
    }
    for (what, form) in [
        ("query", site.q_form),
        ("key", a.k_form),
        ("value", a.v_form),
    ] {
        if form.name() != "bf16" {
            return Some(Err(format!("{what} form {} (requires bf16)", form.name())));
        }
    }
    if a.kv_heads == 0 || !a.heads.is_multiple_of(a.kv_heads) {
        return Some(Err(format!(
            "{} heads over {} key heads",
            a.heads, a.kv_heads
        )));
    }
    if a.keys.runtime() && a.seqs > 1 {
        return None;
    }
    let tune = Flash512MmaTune::at(
        &tree.knobs,
        tessera_lower::plan_target(tree, a.seqs * a.queries),
    );
    let kernel = FlashMma512 {
        a,
        scale: site.scale,
        min_blocks: tune.min_blocks().map(|v| v as u32),
        y_bf16: a.out_form.name() == "bf16",
    };
    let draft = Draft::new(
        kernel,
        [Read::Node(site.q), Read::Node(site.k), Read::Node(site.v)],
        a.seqs * site.out(),
    );
    Some(Ok(vec![draft]))
}

cuda_rule!("flash_mma512", check = check);
