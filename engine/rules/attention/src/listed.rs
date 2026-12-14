//! Masked attention over listed keys, or computed keys by row.

mod passes;
mod split;

use split::{load_tiered4, load_tiered4_inline};

use tessera_codegen::kept::{self, Dense, Layout};
use tessera_codegen::prelude::*;
use tessera_graph::{Op, Order};
use tessera_lower::form::{Load as Stored, kv_read, plain, writable};
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Launch, Needs, Read, Shape, Source, Step, T, Term, Tree,
};

/// Elements one wide load brings per lane.
const WIDE: u32 = 4;

/// SIMD groups sharing one query row and head.
const WARPS: u32 = 8;

tessera_registry::knob_table! {
    kernel "listed_fused";
    warps = WARPS as usize, knob 1..=32;
    reg_slots = MAX_SLOTS, knob 4..=MAX_SLOTS as u64;
}

/// Floats of a head one lane holds in registers.
const MAX_SLOTS: usize = 20;

/// Unroll bound for per-lane wide-load loops.
const MAX_QUADS: u32 = (MAX_SLOTS / WIDE as usize) as u32;

/// Fused split-K attention: `splits` groups per query and head.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn listed_attend(
    #[form(q_form)] q: Buf<Dyn>,
    #[form(k_form)] k: Buf<Dyn>,
    #[form(v_form)] v: Buf<Dyn>,
    ids: Buf<U32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    sinks: Buf<F32>,
    rel_bias: Buf<F32>,
    slot_bias: Buf<F32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    #[form(k_form)] k_host: Buf<Dyn>,
    #[form(v_form)] v_host: Buf<Dyn>,
    scale: f32,
    lists: u32,
    queries: u32,
    keys: u32,
    heads: u32,
    kv_heads: u32,
    picks: u32,
    ragged: u32,
    from_list: u32,
    before: u32,
    after: u32,
    sink_mode: u32,
    rel_win: u32,
    bias_stride: u32,
    #[build] lanes: u32,
    #[build] width: u32,
    #[build] warps: u32,
    #[build] splits: u32,
    #[build] threads: u32,
    #[build] tiered: bool,
    #[build] q_form: &'static dyn Stored,
    #[build] k_form: &'static dyn Stored,
    #[build] v_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let list = gid() / (threads * splits);
    if list >= lists {
        return;
    }
    let head = list % heads;
    let row = list / heads;
    let warp = lid() / lanes;
    let l = lane();
    let kv_head = head / (heads / kv_heads);
    let mut slot = row / queries;
    let mut position = keys - queries + row % queries;
    if ragged == 1 {
        slot = slots[row as u64];
        position = positions[row as u64];
    }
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
    let mut q_at = list as u64 * width as u64;
    let quads = (width + lanes * WIDE - 1) / (lanes * WIDE);
    let mut qr = [0.0f32; MAX_SLOTS];
    let mut acc = [0.0f32; MAX_SLOTS];
    for s in (0..quads).unroll(MAX_QUADS) {
        let d = s * (lanes * WIDE) + l * WIDE;
        let b = (s * WIDE) as usize;
        if d < width {
            let qv = q.load4(q_at + d as u64);
            qr[b] = qv.x;
            qr[b + 1] = qv.y;
            qr[b + 2] = qv.z;
            qr[b + 3] = qv.w;
        }
        acc[b] = 0.0;
        acc[b + 1] = 0.0;
        acc[b + 2] = 0.0;
        acc[b + 3] = 0.0;
    }
    let mut peak = f32::NEG_INFINITY;
    let mut total = 0.0f32;
    let mut hits = 0u32;
    let mut start = if from_list == 0 { from } else { 0 };
    if splits > 1 {
        start += (gid() / threads % splits) * warps;
    }
    let mut stop = if from_list == 0 && to < picks {
        to
    } else {
        picks
    };
    if from_list == 1 && picks > 0 {
        let base = row as u64 * picks as u64;
        if ids[base + (picks - 1) as u64] >= keys {
            let mut lo = 0u32;
            let mut hi = picks;
            for step in 0..16 {
                let mid = (lo + hi) / 2;
                if mid < hi {
                    if ids[base + mid as u64] < keys {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
            }
            stop = lo;
        }
    }
    for p in (start + warp..stop).by(warps * splits) {
        let mut j = p;
        if from_list == 1 {
            j = ids[row as u64 * picks as u64 + p as u64];
        }
        if j >= from && j < to {
            let k_at = (kept_row(slot, j) as u64 * kv_heads as u64 + kv_head as u64) * width as u64;
            let mut host = false;
            if tiered {
                host = kept_tier(slot, j) != 0;
            }
            let mut dot = 0.0f32;
            for s in (0..quads).unroll(MAX_QUADS) {
                let d = s * (lanes * WIDE) + l * WIDE;
                let b = (s * WIDE) as usize;
                if d < width {
                    let kv = load_tiered4(k, k_host, k_at + d as u64, host, tiered, k_form);
                    dot += qr[b] * kv.x + qr[b + 1] * kv.y + qr[b + 2] * kv.z + qr[b + 3] * kv.w;
                }
            }
            dot = sum32(dot);
            let mut score = dot * scale;
            if rel_win > 0 && j <= position && position - j < rel_win {
                score += rel_bias[list as u64 * rel_win as u64 + (position - j) as u64];
            }
            if bias_stride > 0 {
                let at = (slot as u64 * bias_stride as u64 + j as u64) * kv_heads as u64
                    + kv_head as u64;
                score += slot_bias[at];
            }
            hits = 1;
            // A -inf score weighs zero, yet its values still count.
            let dropped = score.to_bits() == 0xff80_0000;
            let seen = (total.to_bits() & 0x7fff_ffff) != 0;
            let next = if seen { max(peak, score) } else { score };
            let prev = if seen { total * exp(peak - next) } else { 0.0 };
            let wt = exp(score - if dropped { 0.0 } else { next });
            let sum_l = prev + wt;
            let live = (sum_l.to_bits() & 0x7fff_ffff) != 0;
            let old_s = if live { prev / sum_l } else { 1.0 };
            let new_s = if live { wt / sum_l } else { wt };
            peak = next;
            total = sum_l;
            for s in (0..quads).unroll(MAX_QUADS) {
                let d = s * (lanes * WIDE) + l * WIDE;
                let b = (s * WIDE) as usize;
                if d < width {
                    let vv = load_tiered4(v, v_host, k_at + d as u64, host, tiered, v_form);
                    // A quarter-scaled running mean cannot overflow.
                    acc[b] = acc[b] * old_s + new_s * (vv.x * 0.25);
                    acc[b + 1] = acc[b + 1] * old_s + new_s * (vv.y * 0.25);
                    acc[b + 2] = acc[b + 2] * old_s + new_s * (vv.z * 0.25);
                    acc[b + 3] = acc[b + 3] * old_s + new_s * (vv.w * 0.25);
                }
            }
        }
    }
    let mut m_s = shared::<f32>(warps);
    let mut l_s = shared::<f32>(warps);
    let mut o_s = shared::<f32>(warps * width);
    if l == 0 {
        // A dead warp that saw keys leaves a NaN.
        let dead = (total.to_bits() & 0x7fff_ffff) == 0;
        let mark = if hits > 0 { peak * total } else { 0.0 };
        m_s[warp] = if dead { mark } else { peak };
        l_s[warp] = total;
    }
    for s in (0..quads).unroll(MAX_QUADS) {
        let d = s * (lanes * WIDE) + l * WIDE;
        let b = (s * WIDE) as usize;
        if d < width {
            let o = warp * width + d;
            o_s[o] = acc[b];
            o_s[o + 1] = acc[b + 1];
            o_s[o + 2] = acc[b + 2];
            o_s[o + 3] = acc[b + 3];
        }
    }
    barrier();
    let mut sink = f32::NEG_INFINITY;
    if sink_mode == 1 {
        sink = sinks[head as u64];
    }
    if sink_mode == 2 {
        sink = sinks[list as u64];
    }
    let mut best = sink;
    let mut hole = 0.0f32;
    let mut any_hit = 0u32;
    for w in 0..warps {
        if (l_s[w].to_bits() & 0x7fff_ffff) != 0 {
            best = max(best, m_s[w]);
            any_hit = 1;
        } else {
            if (m_s[w].to_bits() & 0x7fff_ffff) != 0 {
                any_hit = 1;
            }
            hole += m_s[w];
        }
    }
    let mut denom = 0.0f32;
    if sink_mode > 0 && sink.to_bits() != 0xff80_0000 {
        denom = exp(sink - best);
    }
    for w in 0..warps {
        if (l_s[w].to_bits() & 0x7fff_ffff) != 0 {
            denom += l_s[w] * exp(m_s[w] - best);
        }
    }
    let empty = (denom.to_bits() & 0x7fff_ffff) == 0;
    // Empty picks yield zero. Zero weight yields NaN.
    let mut inv = if any_hit == 0 {
        0.0
    } else if empty {
        hole
    } else {
        1.0 / denom
    };
    if splits > 1 {
        // A part keeps its peak, sum and scaled mean.
        q_at = (gid() / threads) as u64 * (width + 2) as u64 + 2;
        if lid() == 0 {
            out[q_at - 2] = if empty { hole } else { best };
            out[q_at - 1] = denom;
        }
        if empty {
            inv = 0.0;
        }
    }
    for d in (lid()..width).by(threads) {
        let mut sum = 0.0f32;
        for w in 0..warps {
            // A dead warp weighs zero, yet passes on a NaN.
            let live = (l_s[w].to_bits() & 0x7fff_ffff) != 0;
            let share = if live { exp(m_s[w] - best) } else { 1.0 };
            sum += o_s[w * width + d] * ((l_s[w] * share) * inv);
        }
        if splits > 1 {
            out[q_at + d as u64] = sum;
        } else {
            // A finite mean stays finite at full scale.
            let r = sum * 4.0;
            let finite = (sum.to_bits() & 0x7f80_0000) != 0x7f80_0000;
            out[q_at + d as u64] = if finite {
                clamp(r, f32::MIN, f32::MAX)
            } else {
                r
            };
        }
    }
}

/// Query rows over `[Seqs, Keys, KvHeads, Width]` keys.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    pub len: usize,
    pub seqs: usize,
    /// Queries per sequence. Ragged rows have one each.
    pub queries: usize,
    /// Each slot's keys, up to the launch's capacity.
    pub keys: Extent,
    /// Slot capacity in `k`/`v`, for `kept_row`.
    pub context: usize,
    pub kept: &'static dyn Layout,
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
    pub picks: usize,
    pub ragged: bool,
    /// Without a list, pick `p` is key `p`.
    pub from_list: bool,
    /// 0: none. 1: per head. 2: per list.
    pub sink_mode: usize,
    /// Nearest keys the relative bias covers, or 0.
    pub rel_win: usize,
    /// Axis-1 stride of `slot_bias`, if present.
    pub bias_stride: Option<Extent>,
    pub scale: f32,
    /// Keys a query sees before and after its position.
    pub window: (usize, usize),
    pub q_form: &'static dyn Stored,
    pub k_form: &'static dyn Stored,
    pub v_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

impl Sizes {
    /// Suffix for narrow forms, empty when all are f32.
    pub(crate) fn form_suffix(forms: &[&'static dyn Stored]) -> String {
        if forms.iter().all(|f| !f.narrow()) {
            return String::new();
        }
        let mut out = String::new();
        for f in forms {
            out.push('_');
            out.push_str(f.name());
        }
        out
    }

    /// One score per row, head and pick.
    pub(super) fn scores(&self) -> usize {
        self.lists() * self.picks
    }

    /// One list of picks per row and head.
    pub(crate) fn lists(&self) -> usize {
        self.len / self.width
    }

    /// Buffer arguments, optional host KV pointers, and any page table.
    fn buffers(&self, step: &Step, host_reads: &[usize]) -> Vec<Arg> {
        let mut args: Vec<Arg> = (0..step.reads.len())
            .map(|i| step.read(i))
            .chain([step.out()])
            .collect();
        if self.kept.page().is_some() {
            args.extend(host_reads.iter().map(|&i| Arg::KeptHost(step.reads[i])));
        }
        args.extend(step.kept_for(self.kept, !self.from_list));
        args
    }

    /// Trailing scalar arguments for `kept`.
    fn kept_scalars(&self) -> impl Iterator<Item = Arg> {
        self.kept
            .values(self.seqs, self.context)
            .into_iter()
            .map(|v| Arg::count(v as usize))
    }

    /// The launch of `step` over `len` threads, `scale` if given.
    pub(super) fn launch(
        &self,
        step: &Step,
        len: usize,
        scale: Option<f32>,
        host_reads: &[usize],
    ) -> Vec<Launch> {
        let mut args = self.buffers(step, host_reads);
        if let Some(scale) = scale {
            args.push(Arg::value(&scale));
        }
        args.push(Arg::count(len));
        args.push(Arg::count(self.queries));
        args.push(Arg::size(self.keys));
        let counts = [self.heads, self.kv_heads, self.width, self.picks];
        let (ragged, listed) = (usize::from(self.ragged), usize::from(self.from_list));
        match scale {
            Some(_) => {
                let flags = [ragged, listed, self.window.0, self.window.1, self.rel_win];
                args.extend(counts.into_iter().chain(flags).map(Arg::count));
                args.push(self.bias_stride.map_or(Arg::count(0), Arg::size));
            }
            None => {
                args.extend(
                    counts
                        .into_iter()
                        .chain([ragged | listed << 1])
                        .map(Arg::count),
                );
            }
        }
        args.extend(self.kept_scalars());
        vec![Launch {
            args,
            shape: Shape::Line(len),
        }]
    }

    /// Checks whether `width` fits `lanes` lanes' registers.
    fn check_fused(&self, lanes: usize) -> Result<(), String> {
        self.check_fused_cap(lanes, MAX_SLOTS)
    }

    fn check_fused_cap(&self, lanes: usize, slots: usize) -> Result<(), String> {
        if !self.width.is_multiple_of(WIDE as usize) {
            return Err(format!(
                "head width {} is not a multiple of {WIDE}",
                self.width
            ));
        }
        let most = slots * lanes;
        if self.width > most {
            return Err(format!("head width {} exceeds max {most}", self.width));
        }
        Ok(())
    }

    fn check_slots(&self, tree: &Tree) -> Result<(), String> {
        let target = crate::plan_target(tree, self.lists() / self.heads);
        let slots = Tune::at(&tree.knobs, target).reg_slots();
        self.check_fused_cap(tree.lanes, slots)
    }
}

/// Fused split-K attention over listed or ragged keys.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = split::name(self.2),
    sizes = [self.0.len, self.0.keys.most(), self.0.picks],
    work = self.0.scores() * self.0.width,
    guess = split::guess(self.2),
    needs = attend_needs(self),
    order = Order::PerConfig,
    accepts = attend_accepts,
    emits = attend_emits,
    source = attend_source,
    launches = attend_launches,
    load = split::load,
    shape = Shape::grid((self.0.lists() * self.2 as usize, 1), self.1 as usize * self.3),
)]
/// Sizes, SIMD groups, splits, lanes per SIMD group.
pub(crate) struct ListedAttend(pub Sizes, pub u32, pub u32, pub usize);

fn attend_accepts(k: &ListedAttend, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.0.q_form.name(),
        1 => form.name() == k.0.k_form.name(),
        2 => form.name() == k.0.v_form.name(),
        3 if !k.0.from_list => true,
        4 | 5 if !k.0.ragged => true,
        6 if k.0.sink_mode == 0 => true,
        7 if k.0.rel_win == 0 => true,
        8 if k.0.bias_stride.is_none() => true,
        _ => !form.narrow(),
    }
}

fn attend_emits(k: &ListedAttend, form: &dyn Stored) -> bool {
    form.name() == k.0.out_form.name()
}

fn attend_source(k: &ListedAttend) -> Source {
    let (s, warps, tiered) = (&k.0, k.1, k.0.kept.page().is_some());
    let mut raw = listed_attend_ir(
        k.3 as u32,
        s.width as u32,
        warps,
        k.2,
        warps * k.3 as u32,
        tiered,
        s.q_form,
        s.k_form,
        s.v_form,
        s.out_form,
    );
    if !tiered {
        raw.params
            .retain(|p| !matches!(p.name(), "k_host" | "v_host"));
    }
    let body = kept::attach(raw, s.kept);
    let tag = match (k.2, warps) {
        (1, WARPS) => String::new(),
        (1, _) => format!("_w{warps}"),
        (splits, _) => format!("_w{warps}_s{splits}"),
    };
    let suffix = Sizes::form_suffix(&[s.q_form, s.k_form, s.v_form, s.out_form]);
    Source::named(
        body,
        format!(
            "plan_{}_{}_{}{suffix}{tag}",
            split::name(k.2),
            s.kept.name(),
            s.width
        ),
    )
}

fn attend_needs(k: &ListedAttend) -> Needs {
    let warps = k.1 as usize;
    Needs {
        lanes: k.3,
        group_bytes: 4 * (warps * (k.0.width + 2)),
        group_threads: warps * k.3,
        lacks: split::lacks(k.2),
        ..Needs::default()
    }
}

fn attend_launches(k: &ListedAttend, step: &Step) -> Vec<Launch> {
    let s = k.0;
    let (lists, shape) = (s.lists(), k.shape().expect("a grid"));
    let mut args = s.buffers(step, &[1, 2]);
    args.push(Arg::value(&s.scale));
    args.push(Arg::count(lists));
    args.push(Arg::count(s.queries));
    args.push(Arg::size(s.keys));
    let counts = [
        s.heads,
        s.kv_heads,
        s.picks,
        usize::from(s.ragged),
        usize::from(s.from_list),
        s.window.0,
        s.window.1,
        // The merge folds the sinks of split lists.
        if k.2 > 1 { 0 } else { s.sink_mode },
        s.rel_win,
    ];
    args.extend(counts.into_iter().map(Arg::count));
    args.push(s.bias_stride.map_or(Arg::count(0), Arg::size));
    args.extend(s.kept_scalars());
    vec![Launch { args, shape }]
}

/// Ragged or whole attention: listed keys, sinks, or bias.
pub fn site(tree: &Tree, at: T) -> Option<(Sizes, [T; 9])> {
    let node = tree.node(at);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if a.tree {
        return None;
    }
    let (q, k, v) = (node.args[0], node.args[1], node.args[2]);
    let wide = |t: T| &tree.node(t).shape;
    let &[seqs, most, kv_heads, _] = &wide(k)[..] else {
        return None;
    };
    let (len, queries, heads, width, keys, context, kept, fallback) = if a.ragged {
        let &[rows, heads, width] = &wide(q)[..] else {
            return None;
        };
        let (kept, context): (&'static dyn Layout, usize) =
            match (&tree.node(k).term, &tree.node(v).term) {
                (Term::Op(Op::Append(ki)), Term::Op(Op::Append(vi))) => {
                    let (_, layout, ctx) = tree.kept_layout(*ki)?;
                    let (_, vlayout, vctx) = tree.kept_layout(*vi)?;
                    if vlayout != layout || vctx != ctx {
                        return None;
                    }
                    (layout, ctx)
                }
                (Term::Op(Op::Append(_)), _) | (_, Term::Op(Op::Append(_))) => return None,
                _ => (&Dense, most),
            };
        (
            rows * heads * width,
            1,
            heads,
            width,
            tree.node(k).extents[1],
            context,
            kept,
            node.args[4],
        )
    } else {
        if !a.picked && !a.sinks && !a.rel_bias && !a.slot_bias {
            return None;
        }
        let &[_, queries, heads, width] = &wide(q)[..] else {
            return None;
        };
        let keys_ext = tree.node(k).extents[1];
        if keys_ext.runtime() || tree.kept.run(keys_ext.most()) < keys_ext.most() {
            return None;
        }
        let keys = keys_ext.most();
        (
            seqs * queries * heads * width,
            queries,
            heads,
            width,
            Extent::Fixed(keys),
            keys,
            &Dense as &dyn Layout,
            q,
        )
    };
    if wide(v).last() != Some(&width) {
        return None;
    }
    let (ids, picks) = match a.ids_arg() {
        Some(i) => {
            let ids = node.args[i];
            (ids, *wide(ids).last()?)
        }
        None => (fallback, most),
    };
    // Unread buffers stand in for absent slots or ids.
    let [slots, positions] = if a.ragged {
        [node.args[3], node.args[4]]
    } else {
        [ids, ids]
    };
    let sinks = a.sinks_arg().map_or(q, |i| node.args[i]);
    let sink_mode = match a.sinks {
        false => 0,
        true => 1 + usize::from(wide(sinks).len() > 1),
    };
    let rel = a.rel_bias_arg().map_or(q, |i| node.args[i]);
    let rel_win = match a.rel_bias {
        false => 0,
        true => *wide(rel).last()?,
    };
    let (slot_bias, bias_stride) = match a.slot_bias_arg() {
        Some(i) => {
            let sb = node.args[i];
            (sb, Some(tree.node(sb).extents[1]))
        }
        None => (q, None),
    };
    let sizes = Sizes {
        len,
        seqs,
        queries,
        keys,
        context,
        kept,
        heads,
        kv_heads,
        width,
        picks,
        ragged: a.ragged,
        from_list: a.picked,
        sink_mode,
        rel_win,
        bias_stride,
        scale: a.scale,
        window: a.mask.window(most),
        q_form: plain(tree.node(q).form),
        k_form: kv_read(tree.node(k).form),
        v_form: kv_read(tree.node(v).form),
        out_form: writable(node.form),
    };
    Some((
        sizes,
        [q, k, v, ids, slots, positions, sinks, rel, slot_bias],
    ))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (sizes, reads) = site(tree, at)?;
    Some(sizes.passes(reads))
}

fn propose_fused(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (sizes, reads) = site(tree, at)?;
    let target = crate::plan_target(tree, sizes.lists() / sizes.heads);
    let tune = Tune::at(&tree.knobs, target);
    sizes.check_fused_cap(tree.lanes, tune.reg_slots()).ok()?;
    let warps = tune.warps() as u32;
    Some(vec![Draft::new(
        ListedAttend(sizes, warps, 1, tree.lanes),
        reads,
        sizes.len,
    )])
}

fn why_fused(tree: &Tree, at: T) -> Option<String> {
    let (sizes, _) = site(tree, at)?;
    sizes.check_slots(tree).err()
}

tessera_lower::rule!("listed", propose);
tessera_lower::rule!("listed_fused", propose_fused, why = why_fused);
