//! Intel Xe2 EXLR8 trellis decode rules.

mod decode;
mod mix;
mod moe_decode;
#[cfg(test)]
mod narrow_test;
mod picked;
#[cfg(test)]
mod plan_test;
mod prefill;
#[cfg(test)]
mod prefill_num_test;
mod standalone;
mod tune {
    //! Tuning knobs for Intel trellis prefill.

    tessera_lower::knob_table! {
        kernel "intel_trellis_prefill" as PrefillTune;
        pre_min_rows = 32, knob 1..=65536;
    }

    tessera_lower::knob_table! {
        kernel "intel_picked_trellis_prefill" as PickedPrefillTune;
        pre_min_rows = 64, knob 1..=65536;
        // Two same-expert tiles per weight decode.
        pair = 1, knob 0..=1;
    }

    tessera_lower::knob_table! {
        kernel "intel_trellis_mix" as MixTune;
        bucket_rows = 16, knob 1..=64;
    }
}

#[cfg(any(test, feature = "testutil"))]
pub mod testutil;

use tessera_device::Backend;
use tessera_mem::trellis::{MUL1_F16_BOOK, parse_form_half};

/// One tile block spans 128 channels.
pub(crate) const BLOCK: usize = 128;
/// One group runs 128 work-items per K-stripe.
pub(crate) const THREADS: usize = 128;
/// One dense decode instance handles sixteen rows.
pub(crate) const MAX_ROWS: usize = 16;
/// Backends owned by other crates.
pub(crate) const INTEL_LACKS: &[Backend] = Backend::Intel.others();

pub(crate) const COMMON: &str = include_str!("trellis.kernel");
const DECODE: &str = include_str!("decode.kernel");
const DECODE_MULTI: &str = include_str!("decode_multi.kernel");
pub(crate) const PICKED: &str = concat!(
    include_str!("trellis.kernel"),
    include_str!("picked.kernel")
);
/// Picked text plus the expert-bucketed multi-row fold entries.
pub(crate) const PICKED_FOLD: &str = concat!(
    include_str!("trellis.kernel"),
    include_str!("picked.kernel"),
    include_str!("picked_fold.kernel")
);
const MOE: &str = concat!(include_str!("trellis.kernel"), include_str!("moe.kernel"));
pub(crate) const ROUTE: &str = include_str!("route.kernel");
pub(crate) const MIX: &str = concat!(include_str!("trellis.kernel"), include_str!("mix.kernel"));
pub(crate) const PREFILL: &str =
    concat!(include_str!("route.kernel"), include_str!("prefill.kernel"));

/// Decode entry names of the MoE kernels.
pub(crate) const FC1_ENTRY: &str = "intel_trellis_fc1";
pub(crate) const DOWN_ENTRY: &str = "intel_trellis_down";
/// Entry name of the fused mix kernel.
pub(crate) const MIX_ENTRY: &str = "intel_trellis_mix";
/// Entry name of the picked decode kernel.
pub const PICKED_ENTRY: &str = "intel_trellis_picked";
/// Group memory of the single-pass and reduce entries.
pub(crate) const PICKED_SLM: usize = BLOCK * 4;
/// Group memory of one split group: stripes stage nothing.
pub(crate) const PICKED_SPLIT_SLM: usize = 0;

type MixCache = std::sync::Mutex<std::collections::HashMap<u32, &'static str>>;

/// Specialized fused mix source for one codebook.
pub(crate) fn mix_meta(book: u32) -> &'static str {
    static CACHE: std::sync::OnceLock<MixCache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.entry(book).or_insert_with(|| {
        Box::leak(format!("#define TRELLIS_BOOK {book}u\n{MIX}").into_boxed_str())
    })
}

/// Codebook and half-width bits of an EXLR8 form.
pub(crate) fn parse_book(form: &str) -> Option<(u32, u32)> {
    let (k2, book) = parse_form_half(form)?;
    // The mul1-f16 book is unvalidated. Refuse it.
    (book != MUL1_F16_BOOK).then_some((k2, book))
}

/// Half-widths the XMX prefill block staging covers.
pub(crate) fn prefill_half_ok(k2: u32) -> bool {
    matches!(k2, 4 | 6 | 8)
}

/// A dense source variant covers one to sixteen rows.
pub(crate) fn rows_for(m: usize) -> usize {
    m.next_power_of_two()
}

/// Specialized fc1 source for one gate and up book set.
pub(crate) fn fc1_meta(gk2: u32, gbook: u32, uk2: u32, ubook: u32) -> &'static str {
    static CACHE: std::sync::OnceLock<Fc1Cache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.entry((gk2, gbook, uk2, ubook)).or_insert_with(|| {
        let text = format!(
            "#define TRELLIS_FC1 1
#define TRELLIS_GK2 {gk2}u
#define TRELLIS_GBOOK {gbook}u
             #define TRELLIS_UK2 {uk2}u
#define TRELLIS_UBOOK {ubook}u
{MOE}"
        );
        Box::leak(text.into_boxed_str())
    })
}

/// Specialized down source for one down book set.
pub(crate) fn down_meta(dk2: u32, dbook: u32) -> &'static str {
    static CACHE: std::sync::OnceLock<DownCache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.entry((dk2, dbook)).or_insert_with(|| {
        let text = format!(
            "#define TRELLIS_DOWN 1
#define TRELLIS_DK2 {dk2}u
#define TRELLIS_DBOOK {dbook}u
{MOE}"
        );
        Box::leak(text.into_boxed_str())
    })
}

type Cache = std::sync::Mutex<
    std::collections::HashMap<(u32, u32, usize, usize, usize), (&'static str, &'static str)>,
>;

type MultiCache = std::sync::Mutex<
    std::collections::HashMap<(u32, u32, usize, usize, usize), (&'static str, &'static str)>,
>;

type Fc1Cache = std::sync::Mutex<std::collections::HashMap<(u32, u32, u32, u32), &'static str>>;

type DownCache = std::sync::Mutex<std::collections::HashMap<(u32, u32), &'static str>>;

/// Reduce source and entry of a split dense kernel.
pub(crate) fn dense_meta_red(
    k2: u32,
    book: u32,
    rows: usize,
    stripes: usize,
    tile_read: usize,
) -> (&'static str, &'static str) {
    let (text, entry) = dense_meta_stripes(k2, book, rows, stripes, tile_read);
    static CACHE: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    *guard
        .entry((k2, book, rows, stripes, tile_read))
        .or_insert_with(|| {
            let red: &'static str = Box::leak(format!("{entry}_red").into_boxed_str());
            (text, red)
        })
}

/// Specialized dense source for one codebook, stripes and tile load.
pub(crate) fn dense_meta_stripes(
    k2: u32,
    book: u32,
    rows: usize,
    stripes: usize,
    tile_read: usize,
) -> (&'static str, &'static str) {
    static CACHE: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    *guard
        .entry((k2, book, rows, stripes, tile_read))
        .or_insert_with(|| {
            let mut tail = String::new();
            if stripes > 1 {
                tail.push_str(&format!("_s{stripes}"));
            }
            if tile_read != 0 {
                tail.push_str("_d2");
            }
            let split = usize::from(rows == 1 && stripes > 1);
            let entry = format!("intel_trellis_k{k2}_b{book}_r{rows}{tail}");
            let text = format!(
                "#define TRELLIS_K2 {k2}u\n#define TRELLIS_BOOK {book}u\n\
                 #define TRELLIS_ROWS {rows}u\n#define TRELLIS_KSTRIPES {stripes}u\n\
                 #define TRELLIS_TILE_READ {tile_read}u\n\
                 #define TRELLIS_SPLIT {split}u\n\
                 #define INTEL_TRELLIS_ENTRY {entry}\n\
                 #define INTEL_TRELLIS_ENTRY_RED {entry}_red\n{COMMON}{DECODE}"
            );
            let text: &'static str = Box::leak(text.into_boxed_str());
            let entry: &'static str = Box::leak(entry.into_boxed_str());
            (text, entry)
        })
}

/// Multi-row dense source and entry, folded in pairs.
pub(crate) fn dense_meta_multi(
    k2: u32,
    book: u32,
    rows: usize,
    stripes: usize,
    tile_read: usize,
) -> (&'static str, &'static str) {
    static CACHE: std::sync::OnceLock<MultiCache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    *guard
        .entry((k2, book, rows, stripes, tile_read))
        .or_insert_with(|| {
            let mut tail = String::new();
            if stripes > 1 {
                tail.push_str(&format!("_s{stripes}"));
            }
            if tile_read != 0 {
                tail.push_str("_d2");
            }
            let split = usize::from(stripes > 1);
            let entry = format!("intel_trellis_k{k2}_b{book}_r{rows}{tail}_m{rows}");
            let text = format!(
                "#define TRELLIS_K2 {k2}u\n#define TRELLIS_BOOK {book}u\n\
                 #define TRELLIS_ROWS {rows}u\n#define TRELLIS_FOLD 2u\n\
                 #define TRELLIS_KSTRIPES {stripes}u\n\
                 #define TRELLIS_TILE_READ {tile_read}u\n\
                 #define TRELLIS_SPLIT {split}u\n\
                 #define INTEL_TRELLIS_ENTRY {entry}\n\
                 #define INTEL_TRELLIS_ENTRY_RED {entry}_red\n{COMMON}{DECODE_MULTI}"
            );
            let text: &'static str = Box::leak(text.into_boxed_str());
            let entry: &'static str = Box::leak(entry.into_boxed_str());
            (text, entry)
        })
}

/// Reduce source and entry of a multi-row split dense kernel.
pub(crate) fn dense_meta_multi_red(
    k2: u32,
    book: u32,
    rows: usize,
    stripes: usize,
    tile_read: usize,
) -> (&'static str, &'static str) {
    let (text, entry) = dense_meta_multi(k2, book, rows, stripes, tile_read);
    let red: &'static str = Box::leak(format!("{entry}_red").into_boxed_str());
    (text, red)
}

/// Defines every picked module starts with.
fn picked_head(k2: u32, book: u32, stripes: usize, tile_read: usize, narrow: usize) -> String {
    let split = format!("{PICKED_ENTRY}_s{stripes}");
    format!(
        "#define TRELLIS_K2 {k2}u\n\
         #define TRELLIS_BOOK {book}u\n\
         #define TRELLIS_PICKED_STRIPES {stripes}u\n\
         #define TRELLIS_PICKED_READ {tile_read}u\n\
         #define TRELLIS_NARROW_SHORT {narrow}u\n\
         #define INTEL_TRELLIS_PICKED_ENTRY {PICKED_ENTRY}\n\
         #define INTEL_TRELLIS_PICKED_SPLIT {split}\n\
         #define INTEL_TRELLIS_PICKED_RED {split}_red\n"
    )
}

/// The cached value for `key`, built once and leaked.
fn leak_cached<K: std::hash::Hash + Eq, V>(
    cache: &std::sync::Mutex<std::collections::HashMap<K, &'static V>>,
    key: K,
    make: impl FnOnce() -> V,
) -> &'static V {
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .entry(key)
        .or_insert_with(|| Box::leak(Box::new(make())))
}

/// Picked source for one codebook, stripe count and tile read.
pub(crate) fn picked_meta(
    k2: u32,
    book: u32,
    stripes: usize,
    tile_read: usize,
    narrow: usize,
) -> &'static Picked {
    static CACHE: std::sync::OnceLock<PickedCache> = std::sync::OnceLock::new();
    let key = (k2, book, stripes, tile_read, narrow);
    leak_cached(CACHE.get_or_init(Default::default), key, || {
        let split = format!("{PICKED_ENTRY}_s{stripes}");
        let red = format!("{split}_red");
        let text = picked_head(k2, book, stripes, tile_read, narrow) + PICKED;
        Picked {
            text: Box::leak(text.into_boxed_str()),
            split: Box::leak(split.into_boxed_str()),
            red: Box::leak(red.into_boxed_str()),
        }
    })
}

/// Picked source and the entry names of its K-split pair.
pub(crate) struct Picked {
    /// Compiled source, carrying the codebook defines.
    pub(crate) text: &'static str,
    /// Entry writing per-stripe partials.
    pub(crate) split: &'static str,
    /// Entry summing the stripes and applying the output rotation.
    pub(crate) red: &'static str,
}

type PickedCache =
    std::sync::Mutex<std::collections::HashMap<(u32, u32, usize, usize, usize), &'static Picked>>;

/// Fold source for one codebook, stripes and narrow.
pub(crate) fn picked_fold_meta(
    k2: u32,
    book: u32,
    stripes: usize,
    tile_read: usize,
    bm: usize,
    narrow: usize,
) -> &'static PickedFold {
    static CACHE: std::sync::OnceLock<PickedFoldCache> = std::sync::OnceLock::new();
    let key = (k2, book, stripes, tile_read, bm, narrow);
    leak_cached(CACHE.get_or_init(Default::default), key, || {
        let entry = format!("{PICKED_ENTRY}_fold_self_b{bm}_s{stripes}");
        let text = format!(
            "{}#define TRELLIS_PICKED_BM {bm}u\n\
             #define INTEL_TRELLIS_PICKED_GROUP {entry}\n{PICKED_FOLD}",
            picked_head(k2, book, stripes, tile_read, narrow)
        );
        PickedFold {
            text: Box::leak(text.into_boxed_str()),
            entry: Box::leak(entry.into_boxed_str()),
        }
    })
}

/// Fold source and the entry of its self-grouping walk.
pub(crate) struct PickedFold {
    /// Compiled source, carrying the codebook and fold defines.
    pub(crate) text: &'static str,
    /// Entry grouping this launch's picks by expert.
    pub(crate) entry: &'static str,
}

type PickedFoldCache = std::sync::Mutex<
    std::collections::HashMap<(u32, u32, usize, usize, usize, usize), &'static PickedFold>,
>;
