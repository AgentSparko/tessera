//! Split-K decode: many groups per list, then a merge.

use super::*;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Backend, GUESS, Load, Ops};

/// The split is tuned for Metal's many small cores.
const LACKS: &[Backend] = Backend::Metal.others();

tessera_kernel_registry::knob_table! {
    kernel "listed_split";
    // More rows go to the tiled kernel.
    row_cap = 16, knob 2..=128;
    // Fewer keys leave each group too little work.
    min_keys = 256, knob 32..=4096;
    // Groups sharing one query row and head.
    splits = 16, knob 2..=64;
    // SIMD groups in each of those groups.
    warps = 4, knob 4..=8;
}

/// The fused kernel's cost curve, whole or split.
pub(super) fn name(splits: u32) -> &'static str {
    match splits {
        1 => "listed_attend",
        _ => "listed_split",
    }
}

/// Seconds per multiply-add, until measured.
pub(super) fn guess(splits: u32) -> f64 {
    match splits {
        1 => 1e-10,
        _ => GUESS,
    }
}

/// Backends a kernel of `splits` leaves out.
pub(super) fn lacks(splits: u32) -> &'static [Backend] {
    match splits {
        1 => &[],
        _ => LACKS,
    }
}

/// Split lists: one key per SIMD group per trip.
pub(super) fn load(k: &ListedAttend, _: usize) -> Option<Load> {
    let (s, warps, splits, lanes) = (&k.0, k.1 as usize, k.2 as usize, k.3);
    if splits == 1 {
        return None;
    }
    let group = warps * lanes;
    let quads = s.width.div_ceil(lanes * WIDE as usize) as f64;
    let (keys, eb) = (s.seen() as f64, s.k_form.element_bytes());
    // At worst, every row reads its own slot.
    let slots = (s.lists() / s.heads).min(s.seqs.max(1)) as f64;
    let kv = 2.0 * eb * keys * (slots * (s.kv_heads * s.width) as f64);
    let rel =
        if s.rel_win > 0 { 1.0 } else { 0.0 } + if s.bias_stride.is_some() { 1.0 } else { 0.0 };
    Some(Load {
        threads: s.lists() * splits * group,
        group,
        trips: (keys / (warps * splits) as f64).max(1.0),
        // Keys stream without barriers, so loads hide the math.
        trip: Ops {
            loads: 2.0 * quads + rel,
            fresh: 1.0,
            width: WIDE as f64 * eb,
            ..Ops::default()
        },
        reads: vec![(4 * s.len) as f64, kv],
        written: (4 * s.lists() * splits * (s.width + 2)) as f64,
        flight: WIDE as f64 * eb * quads,
        ..Load::default()
    })
}

/// Loads four elements from device or pinned host memory.
#[kernel]
pub(super) fn load_tiered4(
    #[form(form)] dev: Buf<Dyn>,
    #[form(form)] host_buf: Buf<Dyn>,
    at: u64,
    host: bool,
    #[build] tiered: bool,
    #[build] form: &'static dyn Stored,
) -> F32x4 {
    let mut out = F32x4::zero();
    if tiered {
        if host {
            out = host_buf.load4(at);
        } else {
            out = dev.load4(at);
        }
    } else {
        out = dev.load4(at);
    }
    out
}

/// Loads one element from device or pinned host memory.
#[kernel]
pub(super) fn load_tiered1(
    #[form(form)] dev: Buf<Dyn>,
    #[form(form)] host_buf: Buf<Dyn>,
    at: u64,
    host: bool,
    #[build] tiered: bool,
    #[build] form: &'static dyn Stored,
) -> f32 {
    let mut out = 0.0f32;
    if tiered {
        if host {
            out = host_buf[at];
        } else {
            out = dev[at];
        }
    } else {
        out = dev[at];
    }
    out
}

/// One thread per output: merges a list's parts.
#[kernel]
fn listed_merge(
    parts: Buf<F32>,
    sinks: Buf<F32>,
    mut out: BufMut<F32>,
    len: u32,
    heads: u32,
    width: u32,
    splits: u32,
    sink_mode: u32,
) {
    if gid() >= len {
        return;
    }
    let d = gid() % width;
    let list = gid() / width;
    let sink_at = if sink_mode == 1 { list % heads } else { list };
    let mut best = f32::NEG_INFINITY;
    if sink_mode > 0 {
        best = sinks[sink_at as u64];
    }
    let mut denom = 0.0f32;
    let mut sum = 0.0f32;
    // A dead part that saw keys holds a NaN.
    let mut hole = 0.0f32;
    let mut any_hit = 0u32;
    let stride = (width + 2) as u64;
    let at = list as u64 * splits as u64 * stride;
    // Only parts that saw keys carry a sum.
    for s in 0..splits {
        let p = at + s as u64 * stride;
        if (parts[p + 1].to_bits() & 0x7fff_ffff) != 0 {
            best = max(best, parts[p]);
            any_hit = 1;
        } else {
            if (parts[p].to_bits() & 0x7fff_ffff) != 0 {
                any_hit = 1;
            }
            hole += parts[p];
        }
    }
    if sink_mode > 0 && sinks[sink_at as u64].to_bits() != 0xff80_0000 {
        denom = exp(sinks[sink_at as u64] - best);
    }
    for s in 0..splits {
        let p = at + s as u64 * stride;
        if (parts[p + 1].to_bits() & 0x7fff_ffff) != 0 {
            denom += parts[p + 1] * exp(parts[p] - best);
        }
    }
    let inv = if any_hit == 0 {
        0.0
    } else if (denom.to_bits() & 0x7fff_ffff) != 0 {
        1.0 / denom
    } else {
        hole
    };
    // Each part's scaled mean joins by its share.
    for s in 0..splits {
        let p = at + s as u64 * stride;
        // A dead part weighs zero, yet passes on a NaN.
        let live = (parts[p + 1].to_bits() & 0x7fff_ffff) != 0;
        let share = if live { exp(parts[p] - best) } else { 1.0 };
        sum += parts[p + 2 + d as u64] * ((parts[p + 1] * share) * inv);
    }
    // A finite mean stays finite at full scale.
    let r = sum * 4.0;
    let finite = (sum.to_bits() & 0x7f80_0000) != 0x7f80_0000;
    out[gid() as u64] = if finite {
        clamp(r, f32::MIN, f32::MAX)
    } else {
        r
    };
}

/// Each list's parts merged, with its sink.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    listed_merge,
    name = "listed_merge",
    sizes = [self.0.len, self.1 as usize],
    work = self.0.len * self.1 as usize,
    guess = GUESS,
    accepts = merge_accepts,
    launches = merge_launches,
    load = merge_load,
)]
pub(crate) struct ListedMerge(pub Sizes, pub u32);

/// Three passes over a list's parts per output.
fn merge_load(k: &ListedMerge, _: usize) -> Option<Load> {
    let (s, splits) = (&k.0, k.1 as usize);
    let parts = (4 * s.lists() * splits * (s.width + 2)) as f64;
    Some(Load {
        threads: s.len,
        group: 256.min(s.len),
        trips: (3 * splits) as f64,
        trip: Ops {
            float: 3.0,
            special: 1.0,
            loads: 2.0,
            ..Ops::default()
        },
        reads: vec![parts],
        written: (4 * s.len) as f64,
        flight: 8.0,
        ..Load::default()
    })
}

fn merge_accepts(k: &ListedMerge, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 if k.0.sink_mode == 0 => true,
        _ => !form.narrow(),
    }
}

fn merge_launches(k: &ListedMerge, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let counts = [s.len, s.heads, s.width, k.1 as usize, s.sink_mode];
    vec![Launch::plain(step, &counts, Shape::Line(s.len))]
}

/// Checks the rows, keys, forms and head width.
fn check(s: &Sizes, lanes: usize, max_rows: usize, min_keys: usize) -> Result<(), String> {
    if s.from_list {
        return Err("needs every key, not a list".into());
    }
    let rows = s.lists() / s.heads;
    if rows >= max_rows {
        return Err(format!("{rows} rows are not fewer than {max_rows}"));
    }
    if s.keys.most() < min_keys {
        return Err(format!("{} keys are under {min_keys}", s.keys.most()));
    }
    if [s.q_form, s.out_form]
        .iter()
        .any(|f| f.name() != F32_FORM.name())
    {
        return Err("needs f32 queries and output".into());
    }
    let kv = [F32_FORM, BF16_FORM].map(|f| f.name());
    if s.k_form.name() != s.v_form.name() || !kv.contains(&s.k_form.name()) {
        return Err("needs f32 or bf16 keys and values".into());
    }
    s.check_fused(lanes)
}

/// Parts of each list in their own groups, then merged.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (sizes, reads) = site(tree, at)?;
    let target = crate::plan_target(tree, sizes.lists() / sizes.heads);
    let tune = Tune::at(&tree.knobs, target);
    check(&sizes, tree.lanes, tune.row_cap(), tune.min_keys()).ok()?;
    let splits = tune.splits() as u32;
    let warps = tune.warps() as u32;
    let parts = sizes.lists() * splits as usize * (sizes.width + 2);
    let merge = [Read::Draft(0), Read::Node(reads[6])];
    Some(vec![
        Draft::new(ListedAttend(sizes, warps, splits, tree.lanes), reads, parts),
        Draft::new(ListedMerge(sizes, splits), merge, sizes.len),
    ])
}

tessera_lower::rule!("listed_split", propose);
