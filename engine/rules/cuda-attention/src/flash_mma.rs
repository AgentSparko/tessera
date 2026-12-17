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
    name = if self.listed.is_some() { "fast_flash_attend_listed" } else { "fast_flash_attend" },
    sizes = self.a.sizes(),
    work = self.a.seqs * self.a.heads * self.a.queries * self.a.seen() * self.a.width,
    accepts = if input <= 2 { form.name() == "bf16" } else { self.listed.is_some() && form.name() == "u32" },
    emits = io_match(self.y_bf16, form),
    needs = flash_needs(self),
    order = Order::PerConfig,
    source = flash_source(self),
    launches = flash_launches,
    load = flash_load,
    load_key = tessera_lower::load_key((self.a.load_key(), self.scale.to_bits(), (self.warps, self.block_keys, self.listed), self.min_blocks, self.y_bf16)),
    unproven,
)]
struct FlashMma {
    a: Attn,
    scale: f32,
    warps: usize,
    block_keys: usize,
    listed: Option<usize>,
    min_blocks: Option<u32>,
    y_bf16: bool,
}

pub(super) fn flash_mma_needs(dynamic_shared: usize, warps: usize) -> Needs {
    Needs {
        dynamic_shared,
        bf16_tile: true,
        ..needs(Backend::Cuda, 0, 32 * warps)
    }
}

pub(super) fn flash_mma_source(
    src: &'static str,
    entry: &'static str,
    defs: Vec<(&'static str, usize)>,
    y_bf16: bool,
) -> Source {
    let text = cuda_prefixed(src, io_defs(defs, false, y_bf16, false));
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

pub(super) struct MmaLoad {
    pub warps: usize,
    pub bq: usize,
    pub block_keys: usize,
    pub group_bytes: f64,
    pub y_bf16: bool,
    pub listed: Option<usize>,
    pub len: usize,
}

pub(super) fn flash_mma_load(a: &Attn, cfg: MmaLoad) -> Load {
    let threads = 32 * cfg.warps;
    let groups = a.queries.div_ceil(cfg.bq);
    let blocks = groups * a.heads * a.seqs;
    let keys = a.seen() as f64;
    let side = (a.kv_heads * a.width) as f64;
    let bytes = 2.0 * 2.0 * keys * side * (groups * a.seqs) as f64;
    let per_t = |v: f64| v / threads as f64;
    let (rows, width, bk) = (cfg.bq as f64, a.width as f64, cfg.block_keys as f64);
    let mut reads = vec![2.0 * cfg.len as f64, bytes / 2.0, bytes / 2.0];
    if let Some(picks) = cfg.listed {
        reads.push((4 * a.seqs * a.queries * picks) as f64);
    }
    Load {
        threads: blocks * threads,
        group: threads,
        group_bytes: cfg.group_bytes,
        trips: (keys / bk).ceil().max(1.0),
        trip: Ops {
            bf16_flops: per_t(4.0 * rows * bk * width),
            special: per_t(rows * bk),
            float: per_t(3.0 * rows * bk),
            loads: 8.0,
            ..Ops::default()
        },
        reads,
        written: (if cfg.y_bf16 { 2 } else { 4 } * cfg.len) as f64,
        flight: 16.0,
    }
}

fn flash_needs(k: &FlashMma) -> Needs {
    flash_mma_needs(smem(k.a.width, k.block_keys), k.warps)
}

fn flash_source(k: &FlashMma) -> Source {
    let mut defs = vec![
        ("FLASH_D", k.a.width),
        ("FLASH_WARPS", k.warps),
        ("FLASH_BK", k.block_keys),
    ];
    if k.listed.is_some() {
        defs.push(("FLASH_LISTED", 1));
    }
    defs.extend(k.min_blocks.map(|v| ("FLASH_MIN_BLOCKS", v as usize)));
    flash_mma_source(flash_text(), ENTRY, defs, k.y_bf16)
}

fn flash_groups(k: &FlashMma) -> usize {
    k.a.queries.div_ceil(block_rows(k.warps))
}

fn flash_load(k: &FlashMma, len: usize) -> Option<Load> {
    Some(flash_mma_load(
        &k.a,
        MmaLoad {
            warps: k.warps,
            bq: block_rows(k.warps),
            block_keys: k.block_keys,
            group_bytes: 0.0,
            y_bf16: k.y_bf16,
            listed: k.listed,
            len,
        },
    ))
}

fn flash_launches(k: &FlashMma, step: &Step) -> Vec<Launch> {
    whole_launch(
        &k.a,
        &k.scale,
        step,
        flash_groups(k),
        32 * k.warps,
        k.listed,
    )
}

/// One grid over query blocks, heads and sequences.
pub(super) fn whole_launch(
    a: &Attn,
    scale: &f32,
    step: &Step,
    across: usize,
    threads: usize,
    listed: Option<usize>,
) -> Vec<Launch> {
    let buffers = [step.read(0), step.read(1), step.read(2), step.out()];
    let mut args: Vec<Arg> = buffers
        .into_iter()
        .chain([Arg::value(scale)])
        .chain(a.args())
        .chain(a.reach())
        .collect();
    if let Some(picks) = listed {
        args.push(step.read(3));
        args.push(Arg::count(picks));
    }
    let shape = Shape::Grid {
        across,
        down: a.heads * a.seqs,
        threads,
    };
    vec![Launch { args, shape }]
}

/// Read nodes for a plain or listed whole-sequence site.
pub(super) fn whole_reads(site: &sites::Attend, ids: Option<T>) -> Vec<Read> {
    let mut reads = vec![Read::Node(site.q), Read::Node(site.k), Read::Node(site.v)];
    if let Some(id) = ids {
        reads.push(Read::Node(id));
    }
    reads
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

pub(super) type WholeSite = (sites::Attend, Option<(T, usize)>);

/// Validates a whole-sequence or listed bf16 attention site.
pub(super) fn whole_bf16_site(
    tree: &Tree,
    at: T,
    listed: bool,
) -> Option<Result<WholeSite, String>> {
    let (site, list) = if listed {
        let (site, ids) = sites::Attend::listed(tree, at)?;
        let picks = *tree.node(ids).shape.last()?;
        if picks == 0 || site.sizes.keys.runtime() {
            return None;
        }
        (site, Some((ids, picks)))
    } else {
        let site = tree
            .site::<sites::Attend>(at)
            .filter(|s| s.packed.is_none() && s.rows.is_none())?;
        (site, None)
    };
    let a = site.sizes;
    if let Err(e) = bf16_qkv(&site) {
        return Some(Err(e));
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
    Some(Ok((site, list)))
}

/// Whole 16-bit sequences as tensor-core tiles.
fn check_mode(tree: &Tree, at: T, listed: bool) -> Option<Result<Vec<Draft>, String>> {
    let (site, list) = match whole_bf16_site(tree, at, listed)? {
        Ok(found) => found,
        Err(e) => return Some(Err(e)),
    };
    let a = site.sizes;
    if !matches!(a.width, 64 | 128) {
        return Some(Err(format!("head width {} (requires 64 or 128)", a.width)));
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
        listed: list.map(|(_, p)| p),
        min_blocks: tune.min_blocks().map(|v| v as u32),
        y_bf16: a.out_form.name() == "bf16",
    };
    let draft = Draft::new(
        kernel,
        whole_reads(&site, list.map(|(id, _)| id)),
        a.seqs * site.out(),
    );
    Some(Ok(vec![draft]))
}

fn check(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_mode(tree, at, false)
}

fn check_listed(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_mode(tree, at, true)
}

cuda_rule!("fast_flash_attend", check = check);
cuda_rule!("fast_flash_attend_listed", check = check_listed);
