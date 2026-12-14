//! Three-pass listed attention kernels: scores, stats, and mix.

use super::Sizes;
use super::split::{load_tiered1, load_tiered1_inline};
use tessera_codegen::kept;
use tessera_codegen::prelude::*;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Kernel, Launch, Read, Shape, Source, Step, T};

/// One thread per pick: its scaled score, or -inf.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn listed_scores(
    #[form(q_form)] q: Buf<Dyn>,
    #[form(k_form)] k: Buf<Dyn>,
    ids: Buf<U32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    rel_bias: Buf<F32>,
    slot_bias: Buf<F32>,
    mut out: BufMut<F32>,
    #[form(k_form)] k_host: Buf<Dyn>,
    scale: f32,
    len: u32,
    queries: u32,
    keys: u32,
    heads: u32,
    kv_heads: u32,
    width: u32,
    picks: u32,
    ragged: u32,
    from_list: u32,
    before: u32,
    after: u32,
    rel_win: u32,
    bias_stride: u32,
    #[build] tiered: bool,
    #[build] q_form: &'static dyn Stored,
    #[build] k_form: &'static dyn Stored,
) {
    if gid() >= len {
        return;
    }
    let p = gid() % picks;
    let head = (gid() / picks) % heads;
    let row = gid() / (picks * heads);
    // Whole sequences end together. Ragged rows carry slot and position.
    let mut slot = row / queries;
    let mut position = keys - queries + row % queries;
    if ragged == 1 {
        slot = slots[row as u64];
        position = positions[row as u64];
    }
    // Keys the mask lets this query see.
    let from = if position > before {
        position - before
    } else {
        0
    };
    let to = if position + after < keys {
        position + after + 1
    } else {
        keys
    };
    let mut j = p;
    if from_list == 1 {
        j = ids[row as u64 * picks as u64 + p as u64];
    }
    let mut score = f32::NEG_INFINITY;
    if j >= from && j < to {
        let kv_head = head / (heads / kv_heads);
        let k_at = (kept_row(slot, j) as u64 * kv_heads as u64 + kv_head as u64) * width as u64;
        let q_at = (row * heads + head) as u64 * width as u64;
        let mut host = false;
        if tiered {
            host = kept_tier(slot, j) != 0;
        }
        let mut dot = 0.0f32;
        for d in 0..width {
            let kv = load_tiered1(k, k_host, k_at + d as u64, host, tiered, k_form);
            dot += q[q_at + d as u64] * kv;
        }
        score = dot * scale;
        if rel_win > 0 && j <= position && position - j < rel_win {
            let list = (row * heads + head) as u64;
            score += rel_bias[list * rel_win as u64 + (position - j) as u64];
        }
        if bias_stride > 0 {
            let at =
                (slot as u64 * bias_stride as u64 + j as u64) * kv_heads as u64 + kv_head as u64;
            score += slot_bias[at];
        }
    }
    out[gid() as u64] = score;
}

/// One thread per list: peak, total, and kept picks.
#[kernel]
fn listed_stats(
    scores: Buf<F32>,
    sinks: Buf<F32>,
    mut out: BufMut<F32>,
    len: u32,
    picks: u32,
    heads: u32,
    sink_mode: u32,
) {
    if gid() >= len {
        return;
    }
    let head = gid() % heads;
    let at = gid() as u64 * picks as u64;
    let mut sink = f32::NEG_INFINITY;
    if sink_mode == 1 {
        sink = sinks[head as u64];
    }
    if sink_mode == 2 {
        sink = sinks[gid() as u64];
    }
    let mut peak = sink;
    let mut end = 0u32;
    for p in 0..picks {
        let score = scores[at + p as u64];
        peak = max(peak, score);
        if score > f32::NEG_INFINITY {
            end = p + 1;
        }
    }
    let mut total = 0.0f32;
    if sink_mode > 0 && sink > f32::NEG_INFINITY {
        total = exp(sink - peak);
    }
    for p in 0..end {
        let score = scores[at + p as u64];
        if score > f32::NEG_INFINITY {
            total += exp(score - peak);
        }
    }
    let to = gid() as u64 * 3;
    out[to] = peak;
    out[to + 1] = total;
    out[to + 2] = end as f32;
}

/// One thread per output, summed up to the last pick.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn listed_mix(
    scores: Buf<F32>,
    stats: Buf<F32>,
    #[form(v_form)] v: Buf<Dyn>,
    ids: Buf<U32>,
    slots: Buf<U32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    #[form(v_form)] v_host: Buf<Dyn>,
    len: u32,
    queries: u32,
    keys: u32,
    heads: u32,
    kv_heads: u32,
    width: u32,
    picks: u32,
    flags: u32,
    #[build] tiered: bool,
    #[build] v_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    if gid() >= len {
        return;
    }
    // Bit 0: ragged rows. Bit 1: picks from the list.
    let ragged = flags & 1;
    let from_list = flags / 2;
    let d = gid() % width;
    let head = (gid() / width) % heads;
    let row = gid() / (width * heads);
    let mut slot = row / queries;
    if ragged == 1 {
        slot = slots[row as u64];
    }
    let kv_head = head / (heads / kv_heads);
    let at = (row * heads + head) as u64 * picks as u64;
    let stat = (row * heads + head) as u64 * 3;
    let peak = stats[stat];
    let total = stats[stat + 1];
    let end = stats[stat + 2] as u32;
    let mut sum = 0.0f32;
    for p in 0..end {
        let score = scores[at + p as u64];
        if score > f32::NEG_INFINITY {
            let mut j = p;
            if from_list == 1 {
                j = ids[row as u64 * picks as u64 + p as u64];
            }
            let v_at = (kept_row(slot, j) as u64 * kv_heads as u64 + kv_head as u64) * width as u64;
            let mut host = false;
            if tiered {
                host = kept_tier(slot, j) != 0;
            }
            let vv = load_tiered1(v, v_host, v_at + d as u64, host, tiered, v_form);
            sum += exp(score - peak) * vv;
        }
    }
    let mut o = 0.0f32;
    if total > 0.0 {
        o = sum / total;
    }
    out[gid() as u64] = o;
}

impl Sizes {
    /// Three-pass listed attention for any backend.
    pub(super) fn passes(
        self,
        [q, k, v, ids, slots, positions, sinks, rel, bias]: [T; 9],
    ) -> Vec<Draft> {
        let mix = [
            Read::Draft(0),
            Read::Draft(1),
            Read::Node(v),
            Read::Node(ids),
            Read::Node(slots),
        ];
        vec![
            Draft::new(
                ListedScores(self),
                [q, k, ids, slots, positions, rel, bias],
                self.scores(),
            ),
            Draft::new(
                ListedStats(self),
                [Read::Draft(0), Read::Node(sinks)],
                self.lists() * 3,
            ),
            Draft::new(ListedMix(self), mix, self.len),
        ]
    }
}

/// Each listed key's score, for whole sequences or ragged rows.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "listed_scores",
    sizes = [self.0.len, self.0.keys.most(), self.0.picks],
    work = self.0.scores() * self.0.width,
    accepts = scores_accepts,
    source = scores_source,
    launches = scores_launches,
)]
pub(crate) struct ListedScores(pub Sizes);

fn scores_accepts(k: &ListedScores, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.0.q_form.name(),
        1 => form.name() == k.0.k_form.name(),
        2 if !k.0.from_list => true,
        3 | 4 if !k.0.ragged => true,
        5 if k.0.rel_win == 0 => true,
        6 if k.0.bias_stride.is_none() => true,
        _ => !form.narrow(),
    }
}

fn scores_source(k: &ListedScores) -> Source {
    let (s, tiered) = (&k.0, k.0.kept.page().is_some());
    let mut raw = listed_scores_ir(tiered, s.q_form, s.k_form);
    if !tiered {
        raw.params.retain(|p| p.name() != "k_host");
    }
    let body = kept::attach(raw, s.kept);
    let suffix = Sizes::form_suffix(&[s.q_form, s.k_form]);
    Source::named(
        body,
        format!("plan_listed_scores_{}{suffix}", s.kept.name()),
    )
}

fn scores_launches(k: &ListedScores, step: &Step) -> Vec<Launch> {
    k.0.launch(step, k.0.scores(), Some(k.0.scale), &[1])
}

/// Each row and head's peak score, total, and kept picks.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    listed_stats,
    name = "listed_stats",
    sizes = [self.0.len, self.0.picks],
    work = self.0.scores(),
    accepts = stats_accepts,
    launches = stats_launches,
)]
pub(crate) struct ListedStats(pub Sizes);

fn stats_accepts(k: &ListedStats, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 if k.0.sink_mode == 0 => true,
        _ => !form.narrow(),
    }
}

fn stats_launches(k: &ListedStats, step: &Step) -> Vec<Launch> {
    let len = k.0.lists();
    vec![Launch::plain(
        step,
        &[len, k.0.picks, k.0.heads, k.0.sink_mode],
        Shape::Line(len),
    )]
}

/// The softmax of the scores over the listed values.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "listed_mix",
    sizes = [self.0.len, self.0.keys.most(), self.0.picks],
    work = self.0.len * self.0.picks,
    accepts = mix_accepts,
    emits = mix_emits,
    source = mix_source,
    launches = mix_launches,
)]
pub(crate) struct ListedMix(pub Sizes);

fn mix_accepts(k: &ListedMix, input: usize, form: &dyn Stored) -> bool {
    match input {
        2 => form.name() == k.0.v_form.name(),
        3 if !k.0.from_list => true,
        4 if !k.0.ragged => true,
        _ => !form.narrow(),
    }
}

fn mix_emits(k: &ListedMix, form: &dyn Stored) -> bool {
    form.name() == k.0.out_form.name()
}

fn mix_source(k: &ListedMix) -> Source {
    let (s, tiered) = (&k.0, k.0.kept.page().is_some());
    let mut raw = listed_mix_ir(tiered, s.v_form, s.out_form);
    if !tiered {
        raw.params.retain(|p| p.name() != "v_host");
    }
    let body = kept::attach(raw, s.kept);
    let suffix = Sizes::form_suffix(&[s.v_form, s.out_form]);
    Source::named(body, format!("plan_listed_mix_{}{suffix}", s.kept.name()))
}

fn mix_launches(k: &ListedMix, step: &Step) -> Vec<Launch> {
    k.0.launch(step, k.0.len, None, &[2])
}
