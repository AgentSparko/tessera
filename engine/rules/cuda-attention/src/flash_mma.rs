//! Tensor-core whole-sequence attention, for diffusion and encoder blocks.

use super::{LOCAL, io_match};
use tessera_device::{Backend, cuda_prefixed, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_lower::{
    Arg, Attn, ByBackend, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Tree, sites,
};

const ENTRY: &str = "tessera_flash_mma";
/// Key and value tiles, each held twice: in use, arriving.
const TILES: usize = 4;

tessera_device::device_module!(
    flash_text = Cuda("flash_mma.cu", include_str!("flash_mma.cu"), LOCAL)
);

tessera_kernel_registry::knob_table! {
    kernel "fast_flash_attend" as FlashTune;
    warps = 8, knob 2..=16;
    block_keys = 64, knob 16..=128;
    min_blocks, knob 1..=4, unset;
    warps = 4, chip "sm_86";
    block_keys = 48, chip "sm_86";
    warps = 4, chip "sm_89";
    block_keys = 48, chip "sm_89";
    warps = 4, chip "sm_120";
    block_keys = 48, chip "sm_120";
    warps = 4, chip "sm_121";
    block_keys = 48, chip "sm_121";
}

/// Query rows of one block, at 16 rows per warp.
fn block_rows(warps: usize) -> usize {
    16 * warps
}

/// Staged key and value tiles, in bytes of group memory.
fn smem(width: usize, keys: usize) -> usize {
    TILES * keys * width * 2
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_flash_attend",
    sizes = self.a.sizes(),
    work = self.a.seqs * self.a.heads * self.a.queries * self.a.seen() * self.a.width,
    accepts = input > 2 || form.name() == "bf16",
    emits = io_match(self.y_bf16, form),
    needs = flash_needs(self),
    order = Order::PerConfig,
    source = flash_source(self),
    launches = flash_launches,
    load = flash_load,
    load_key = tessera_lower::load_key((self.a.load_key(), self.scale.to_bits(), (self.warps, self.block_keys), self.min_blocks, self.y_bf16)),
    unproven,
)]
struct FlashMma {
    a: Attn,
    scale: f32,
    warps: usize,
    block_keys: usize,
    min_blocks: Option<u32>,
    y_bf16: bool,
}

fn flash_needs(k: &FlashMma) -> Needs {
    Needs {
        dynamic_shared: smem(k.a.width, k.block_keys),
        bf16_tile: true,
        ..needs(Backend::Cuda, 0, 32 * k.warps)
    }
}

fn flash_source(k: &FlashMma) -> Source {
    let mut defs = vec![
        ("FLASH_D", k.a.width),
        ("FLASH_WARPS", k.warps),
        ("FLASH_BK", k.block_keys),
    ];
    defs.extend(k.min_blocks.map(|v| ("FLASH_MIN_BLOCKS", v as usize)));
    let text = cuda_prefixed(flash_text(), io_defs(defs, false, k.y_bf16, false));
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry: ENTRY,
    }
}

fn flash_groups(k: &FlashMma) -> usize {
    k.a.queries.div_ceil(block_rows(k.warps))
}

fn flash_load(k: &FlashMma, len: usize) -> Option<Load> {
    let a = &k.a;
    let threads = 32 * k.warps;
    let blocks = flash_groups(k) * a.heads * a.seqs;
    let keys = a.seen() as f64;
    let side = (a.kv_heads * a.width) as f64;
    let sweeps = flash_groups(k) as f64;
    // Each block streams its head's keys and values once.
    let bytes = 2.0 * 2.0 * keys * side * sweeps * a.seqs as f64;
    let (rows, width, bk) = (16.0, a.width as f64, k.block_keys as f64);
    let per_thread = |flops: f64| flops / 32.0;
    Some(Load {
        threads: blocks * threads,
        group: threads,
        trips: (keys / k.block_keys as f64).ceil(),
        trip: Ops {
            bf16_flops: per_thread(4.0 * rows * bk * width),
            special: per_thread(rows * bk),
            float: per_thread(3.0 * rows * bk),
            loads: 8.0,
            ..Ops::default()
        },
        reads: vec![2.0 * len as f64, bytes / 2.0, bytes / 2.0],
        written: (if k.y_bf16 { 2 } else { 4 } * len) as f64,
        flight: 16.0,
        ..Load::default()
    })
}

fn flash_launches(k: &FlashMma, step: &Step) -> Vec<Launch> {
    whole_launch(&k.a, &k.scale, step, flash_groups(k), 32 * k.warps)
}

/// One grid over query blocks, heads and sequences.
pub(super) fn whole_launch(
    a: &Attn,
    scale: &f32,
    step: &Step,
    across: usize,
    threads: usize,
) -> Vec<Launch> {
    let buffers = [step.read(0), step.read(1), step.read(2), step.out()];
    let args = buffers
        .into_iter()
        .chain([Arg::value(scale)])
        .chain(a.args())
        .chain(a.reach())
        .collect();
    let shape = Shape::Grid {
        across,
        down: a.heads * a.seqs,
        threads,
    };
    vec![Launch { args, shape }]
}

/// Checks that query, key and value are all bf16.
pub(super) fn bf16_qkv(site: &sites::Attend) -> Result<(), String> {
    let a = &site.sizes;
    for (what, form) in [
        ("query", site.q_form),
        ("key", a.k_form),
        ("value", a.v_form),
    ] {
        if form.name() != "bf16" {
            return Err(format!("{what} form {} (requires bf16)", form.name()));
        }
    }
    Ok(())
}

/// Whole 16-bit sequences as tensor-core tiles.
fn check(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let site = tree
        .site::<sites::Attend>(at)
        .filter(|s| s.packed.is_none() && s.rows.is_none())?;
    let a = site.sizes;
    if let Err(e) = bf16_qkv(&site) {
        return Some(Err(e));
    }
    if !matches!(a.width, 64 | 128) {
        return Some(Err(format!("head width {} (requires 64 or 128)", a.width)));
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
    let tune = FlashTune::at(
        &tree.knobs,
        tessera_lower::plan_target(tree, a.seqs * a.queries),
    );
    let (warps, block_keys) = (tune.warps(), tune.block_keys());
    // Each thread stages whole 16-byte pieces of a tile.
    if !block_keys.is_multiple_of(16) || !(block_keys * a.width / 8).is_multiple_of(32 * warps) {
        return Some(Err(format!(
            "block_keys={block_keys} with {warps} warps (stages whole pieces of 16 bytes)"
        )));
    }
    let kernel = FlashMma {
        a,
        scale: site.scale,
        warps,
        block_keys,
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

cuda_rule!("fast_flash_attend", check = check);
