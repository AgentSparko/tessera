//! Split-D tensor-core whole-sequence attention for D=256 and D=512.

use super::flash_mma::{
    MmaLoad, flash_mma_load, flash_mma_needs, flash_mma_source, whole_bf16_site, whole_launch,
    whole_reads,
};
use super::{LOCAL, io_match};
use tessera_device::cuda_rule;
use tessera_graph::Order;
use tessera_lower::{Attn, Draft, Kernel, Source, T, Tree};

const ENTRY_256: &str = "tessera_flash_mma256";
const ENTRY_512: &str = "tessera_flash_mma512";

tessera_device::device_module!(
    flash512_text = Cuda("flash_mma512.cu", include_str!("flash_mma512.cu"), LOCAL)
);

tessera_kernel_registry::knob_table! {
    kernel "flash_mma256" as Flash256MmaTune;
    warps = 8, knob 2..=8;
    block_keys = 32, knob 16..=64;
    nosplit = 0, knob 0..=1;
    shared_kv = 0, knob 0..=1;
    min_blocks, knob 1..=4, unset;
    warps = 4, rows 1..=128;
    warps = 4, rows 256..=u64::MAX, chip "sm_121";
    nosplit = 1, rows 256..=u64::MAX, chip "sm_121";
    shared_kv = 1, rows 513..=u64::MAX, chip "sm_121";
    min_blocks = 2, rows 513..=u64::MAX, chip "sm_121";
}

tessera_kernel_registry::knob_table! {
    kernel "flash_mma512" as Flash512MmaTune;
    block_keys = 16, knob 16..=64;
    min_blocks, knob 1..=2, unset;
    block_keys = 32, chip "sm_120";
    block_keys = 32, chip "sm_121";
}

fn split_d(width: usize, nosplit: bool) -> usize {
    if nosplit { 1 } else { width / 128 }
}

fn block_rows(width: usize, warps: usize, nosplit: bool) -> usize {
    (warps / split_d(width, nosplit)) * 16
}

fn smem_bytes(width: usize, warps: usize, bk: usize, nosplit: bool, shared_kv: bool) -> usize {
    if nosplit {
        let bq = block_rows(width, warps, true);
        let kv_tiles = if shared_kv { 1 } else { 2 };
        (bq + kv_tiles * bk) * width * 2
    } else {
        2 * bk * width * 2 + warps * bk * 64
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = match (self.a.width, self.listed.is_some()) {
        (256, true) => "flash_mma256_listed",
        (256, false) => "flash_mma256",
        (_, true) => "flash_mma512_listed",
        (_, false) => "flash_mma512",
    },
    sizes = self.a.sizes(),
    work = self.a.seqs * self.a.heads * self.a.queries * self.a.seen() * self.a.width,
    accepts = if input <= 2 { form.name() == "bf16" } else { self.listed.is_some() && form.name() == "u32" },
    emits = io_match(self.y_bf16, form),
    needs = flash_mma_needs(smem_bytes(self.a.width, self.warps, self.block_keys, self.nosplit, self.shared_kv), self.warps),
    order = Order::PerConfig,
    source = fm_source(self),
    launches = whole_launch(
        &self.a,
        &self.scale,
        step,
        self.a.queries.div_ceil(block_rows(self.a.width, self.warps, self.nosplit)),
        32 * self.warps,
        self.listed,
    ),
    load = Some(flash_mma_load(
        &self.a,
        MmaLoad {
            warps: self.warps,
            bq: block_rows(self.a.width, self.warps, self.nosplit),
            block_keys: self.block_keys,
            group_bytes: smem_bytes(
                self.a.width,
                self.warps,
                self.block_keys,
                self.nosplit,
                self.shared_kv,
            ) as f64,
            y_bf16: self.y_bf16,
            listed: self.listed,
            len,
        },
    )),
    load_key = tessera_lower::load_key((
        self.a.load_key(), self.scale.to_bits(), (self.warps, self.block_keys, self.nosplit, self.shared_kv, self.listed), self.min_blocks, self.y_bf16
    )),
    unproven,
)]
struct FlashMmaSplit {
    a: Attn,
    scale: f32,
    warps: usize,
    block_keys: usize,
    nosplit: bool,
    shared_kv: bool,
    listed: Option<usize>,
    min_blocks: Option<u32>,
    y_bf16: bool,
}

fn fm_source(k: &FlashMmaSplit) -> Source {
    let mut defs = vec![
        ("FM_D", k.a.width),
        ("FM_WARPS", k.warps),
        ("FM_BK", k.block_keys),
    ];
    if k.nosplit {
        defs.push(("FM_NOSPLIT", 1));
    }
    if k.shared_kv {
        defs.push(("FM_SHARED_KV", 1));
    }
    if k.listed.is_some() {
        defs.push(("FM_LISTED", 1));
    }
    defs.extend(k.min_blocks.map(|v| ("FLASH512_MIN_BLOCKS", v as usize)));
    let entry = if k.a.width == 256 {
        ENTRY_256
    } else {
        ENTRY_512
    };
    flash_mma_source(flash512_text(), entry, defs, k.y_bf16)
}

/// Whole 16-bit D=256 or D=512 sequences on tensor cores.
fn check_width(
    tree: &Tree,
    at: T,
    width: usize,
    listed: bool,
) -> Option<Result<Vec<Draft>, String>> {
    let (site, list) = match whole_bf16_site(tree, at, listed)? {
        Ok(found) => found,
        Err(e) => return Some(Err(e)),
    };
    let a = site.sizes;
    if a.width != width {
        return None;
    }
    let target = tessera_lower::plan_target(tree, a.seqs * a.queries);
    let (warps, block_keys, nosplit, shared_kv, min_blocks) = if width == 256 {
        let tune = Flash256MmaTune::at(&tree.knobs, target);
        let nosplit = tune.nosplit() != 0;
        let shared_kv = nosplit && tune.shared_kv() != 0;
        (
            tune.warps(),
            tune.block_keys(),
            nosplit,
            shared_kv,
            tune.min_blocks().map(|v| v as u32),
        )
    } else {
        let tune = Flash512MmaTune::at(&tree.knobs, target);
        (
            8,
            tune.block_keys(),
            false,
            false,
            tune.min_blocks().map(|v| v as u32),
        )
    };
    let sd = split_d(width, nosplit);
    let chunks = width / 8;
    let threads = 32 * warps;
    let rstep = threads / chunks;
    let bq = block_rows(width, warps, nosplit);
    if !warps.is_multiple_of(sd)
        || !block_keys.is_multiple_of(16)
        || threads < chunks
        || !threads.is_multiple_of(chunks)
        || !block_keys.is_multiple_of(rstep)
        || (nosplit && !bq.is_multiple_of(rstep))
    {
        return Some(Err(format!(
            "warps={warps} block_keys={block_keys} invalid for D={width}"
        )));
    }
    let kernel = FlashMmaSplit {
        a,
        scale: site.scale,
        warps,
        block_keys,
        nosplit,
        shared_kv,
        listed: list.map(|(_, p)| p),
        min_blocks,
        y_bf16: a.out_form.name() == "bf16",
    };
    let draft = Draft::new(
        kernel,
        whole_reads(&site, list.map(|(id, _)| id)),
        a.seqs * site.out(),
    );
    Some(Ok(vec![draft]))
}

fn check_256(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_width(tree, at, 256, false)
}

fn check_512(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_width(tree, at, 512, false)
}

fn check_256_listed(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_width(tree, at, 256, true)
}

fn check_512_listed(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_width(tree, at, 512, true)
}

cuda_rule!("flash_mma256", check = check_256);
cuda_rule!("flash_mma512", check = check_512);
cuda_rule!("flash_mma256_listed", check = check_256_listed);
cuda_rule!("flash_mma512_listed", check = check_512_listed);
