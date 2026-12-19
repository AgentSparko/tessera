//! Portable rules for tree attention, tree-causal mask, and KV compaction.

use crate::common::{
    CompactSpec, TreeAttendSite, compact_drafts, match_compact, match_tree_attend,
};
use tessera_graph::Stage;
use tessera_lower::form::{F32_FORM, Load as Stored, kv_read, plain};
use tessera_lower::kept::{self, Layout};
use tessera_lower::prelude::*;
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Tree, sites,
    small, source,
};

/// One thread per `(row, head)` with 64-bit tree mask.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn cpu_tree_attend_k(
    q: Buf<F32>,
    #[form(k_form)] k: Buf<Dyn>,
    #[form(v_form)] v: Buf<Dyn>,
    ids: Buf<U32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    sinks: Buf<F32>,
    tree_meta: Buf<U32>,
    mut out: BufMut<F32>,
    scale: f32,
    rows: u32,
    keys: u32,
    heads: u32,
    kv_heads: u32,
    k_dim: u32,
    v_dim: u32,
    picks: u32,
    from_list: u32,
    back_win: u32,
    sink_mode: u32,
    #[build] k_form: &'static dyn Stored,
    #[build] v_form: &'static dyn Stored,
) {
    if gid() >= rows * heads {
        return;
    }
    let row = gid() / heads;
    let h = gid() % heads;
    let kvh = h / (heads / kv_heads);
    let slot = slots[row as u64];
    let pos = positions[row as u64];
    let from = if back_win < 0xFFFF_FFFFu32 && pos > back_win {
        pos - back_win
    } else {
        0
    };
    let moff = (row * 3) as u64;
    let base = tree_meta[moff];
    let mask_lo = tree_meta[moff + 1];
    let mask_hi = tree_meta[moff + 2];

    let q_base = ((row * heads + h) * k_dim) as u64;
    let o_base = ((row * heads + h) * v_dim) as u64;
    for d in 0..v_dim {
        out[o_base + d as u64] = 0.0f32;
    }

    let neg = f32::NEG_INFINITY;
    let mut most = neg;
    let mut total = 0.0f32;
    if sink_mode != 0 {
        let s_idx = if sink_mode == 2 {
            (row * heads + h) as u64
        } else {
            h as u64
        };
        let sv = sinks[s_idx];
        if sv > neg {
            most = sv;
            total = 1.0f32;
        }
    }

    let hi = if base <= 0xFFFF_FFBFu32 && base + 64 < keys {
        base + 64
    } else {
        keys
    };
    let full_len = if hi > from { hi - from } else { 0 };
    let limit = if from_list != 0 { picks } else { full_len };

    for p in 0..limit {
        let cand = if from_list != 0 {
            ids[(row * picks + p) as u64]
        } else {
            from + p
        };
        let mut vis = cand >= from && cand < keys;
        if vis && cand >= base {
            let off = cand - base;
            if off < 32 {
                vis = ((mask_lo >> off) & 1) != 0;
            } else if off < 64 {
                vis = ((mask_hi >> (off - 32)) & 1) != 0;
            } else {
                vis = false;
            }
        }
        if vis {
            let krow = kept_row(slot, cand) as u64;
            let kb = (krow * kv_heads as u64 + kvh as u64) * k_dim as u64;
            let mut dot = 0.0f32;
            for d in 0..k_dim {
                dot += q[q_base + d as u64] * k[kb + d as u64];
            }
            let score = dot * scale;
            if score != neg {
                let next = max(most, score);
                let alpha = if most > neg {
                    if most == next {
                        1.0f32
                    } else {
                        exp(most - next)
                    }
                } else {
                    0.0f32
                };
                let w = if score == next {
                    1.0f32
                } else {
                    exp(score - next)
                };
                total = total * alpha + w;
                most = next;
                let vb = (krow * kv_heads as u64 + kvh as u64) * v_dim as u64;
                for d in 0..v_dim {
                    out[o_base + d as u64] = out[o_base + d as u64] * alpha + w * v[vb + d as u64];
                }
            }
        }
    }
    if total > 0.0f32 {
        let inv = 1.0f32 / total;
        for d in 0..v_dim {
            out[o_base + d as u64] = out[o_base + d as u64] * inv;
        }
    }
}

#[derive(Clone, Debug, Kernel)]
#[launch(
    name = "tree_attend_portable",
    sizes = [self.rows, self.heads, self.k_dim, self.v_dim],
    work = self.rows * self.heads * self.keys.most() * self.k_dim,
    guess = GUESS,
    accepts = cpu_att_accepts,
    emits = cpu_att_emits,
    source = cpu_att_source,
    launches = cpu_att_launches,
    load = cpu_att_load,
)]
struct CpuTreeAttend {
    rows: usize,
    seqs: usize,
    keys: Extent,
    context: usize,
    heads: usize,
    kv_heads: usize,
    k_dim: usize,
    v_dim: usize,
    picks: usize,
    from_list: bool,
    back_win: u32,
    sink_mode: usize,
    scale: f32,
    kept: &'static dyn Layout,
    sparse: bool,
    k_form: &'static dyn Stored,
    v_form: &'static dyn Stored,
}

fn cpu_att_accepts(k: &CpuTreeAttend, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 6 => form.name() == F32_FORM.name(),
        1 => form.name() == k.k_form.name(),
        2 => form.name() == k.v_form.name(),
        _ => !form.narrow(),
    }
}

fn cpu_att_emits(_: &CpuTreeAttend, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}

fn cpu_att_source(k: &CpuTreeAttend) -> Source {
    let body = kept::attach(cpu_tree_attend_k_ir(k.k_form, k.v_form), k.kept);
    let entry = format!(
        "cpu_tree_attend_{}_{}_{}",
        k.kept.name(),
        k.k_form.name(),
        k.v_form.name()
    );
    Source::named(body, entry)
}

fn cpu_att_load(k: &CpuTreeAttend, _: usize) -> Option<Load> {
    let kv_rows = if k.from_list { k.picks } else { k.keys.most() }.max(1);
    let kv_bytes = (k.k_form.bytes(k.kv_heads * kv_rows * k.k_dim)
        + k.v_form.bytes(k.kv_heads * kv_rows * k.v_dim)) as f64;
    let out_bytes = (4 * k.rows * k.heads * k.v_dim) as f64;
    let dim = (k.k_dim + k.v_dim) as f64;
    Some(Load {
        threads: k.rows * k.heads,
        group: 1,
        trips: kv_rows as f64,
        trip: Ops {
            float: 2.0 * dim,
            loads: dim,
            width: 4.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![kv_bytes],
        written: out_bytes,
        flight: 64.0,
        ..Load::default()
    })
}

fn cpu_att_launches(k: &CpuTreeAttend, step: &Step) -> Vec<Launch> {
    let jobs = k.rows * k.heads;
    let table = step.kept_for(k.kept, !k.sparse);
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(6),
        step.read(7),
        step.out(),
    ];
    if let Some(t) = table {
        args.push(t);
    }
    args.extend([
        Arg::value(&k.scale),
        Arg::count(k.rows),
        Arg::size(k.keys),
        Arg::count(k.heads),
        Arg::count(k.kv_heads),
        Arg::count(k.k_dim),
        Arg::count(k.v_dim),
        Arg::count(k.picks),
        Arg::count(usize::from(k.from_list)),
        Arg::count(k.back_win as usize),
        Arg::count(k.sink_mode),
    ]);
    for v in k.kept.values(k.seqs, k.context) {
        args.push(Arg::count(v as usize));
    }
    vec![Launch {
        args,
        shape: small(jobs),
    }]
}

fn propose_cpu_tree_attend(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let s: TreeAttendSite = match_tree_attend(tree, at, false)?;
    let kf = kv_read(s.k_form);
    let vf = kv_read(s.v_form);
    let ok_form = |f: &dyn Stored, dim: usize| match f.name() {
        "int4" => dim == 576,
        "int4_512" => dim == 512,
        _ => true,
    };
    if !ok_form(kf, s.k_dim) || !ok_form(vf, s.v_dim) {
        return None;
    }
    let ids = s.ids.unwrap_or(s.slots);
    let sinks = s.sinks.unwrap_or(s.q);
    let reads = [s.q, s.k, s.v, ids, s.slots, s.positions, sinks, s.tree_meta];
    let kernel = CpuTreeAttend {
        rows: s.rows,
        seqs: s.seqs,
        keys: s.keys,
        context: s.context,
        heads: s.heads,
        kv_heads: s.kv_heads,
        k_dim: s.k_dim,
        v_dim: s.v_dim,
        picks: s.picks,
        from_list: s.ids.is_some(),
        back_win: s.back_win,
        sink_mode: s.sink_mode,
        scale: s.scale,
        kept: s.kept,
        sparse: s.sparse,
        k_form: kf,
        v_form: vf,
    };
    Some(vec![Draft::new(kernel, reads, s.rows * s.heads * s.v_dim)])
}

/// Masks non-ancestor columns to `-inf` using `[Rows, 3]` tree metadata.
#[kernel]
fn cpu_tree_causal_k(
    #[form(x_form)] x: Buf<Dyn>,
    meta: Buf<U32>,
    mut out: BufMut<F32>,
    len: u32,
    width: u32,
    #[build] x_form: &'static dyn Stored,
) {
    if gid() >= len {
        return;
    }
    let row = gid() / width;
    let col = gid() % width;
    let moff = (row * 3) as u64;
    let base = meta[moff];
    let mask_lo = meta[moff + 1];
    let mask_hi = meta[moff + 2];
    let mut vis = col < base;
    if !vis {
        let off = col - base;
        if off < 32 {
            vis = ((mask_lo >> off) & 1) != 0;
        } else if off < 64 {
            vis = ((mask_hi >> (off - 32)) & 1) != 0;
        }
    }
    out[gid() as u64] = if vis {
        x[gid() as u64]
    } else {
        f32::NEG_INFINITY
    };
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    cpu_tree_causal_k(self.x_form),
    name = "cpu_tree_causal",
    threads = self.len,
    work = self.len,
    guess = GUESS,
    accepts = causal_accepts,
    emits = causal_emits,
    source = causal_source,
)]
struct CpuTreeCausal {
    len: usize,
    width: usize,
    x_form: &'static dyn Stored,
}

fn causal_accepts(k: &CpuTreeCausal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        _ => !form.narrow(),
    }
}

fn causal_emits(_: &CpuTreeCausal, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}

fn causal_source(k: &CpuTreeCausal) -> Source {
    let body = cpu_tree_causal_k_ir(k.x_form);
    source(&format!("cpu_tree_causal_{}", k.x_form.name()), body)
}

fn propose_cpu_tree_causal(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Stage = tree.site(at)?;
    let (Stage::TreeCausal, Some(_)) = (&site.stage, site.operand) else {
        return None;
    };
    let kernel = CpuTreeCausal {
        len: site.len,
        width: site.width,
        x_form: plain(tree.node(site.x).form),
    };
    Some(vec![Draft::new(kernel, site.reads(), site.len)])
}

/// Snapshot byte-column compaction (`rows <= 64`).
#[kernel]
#[allow(clippy::too_many_arguments)]
fn cpu_kv_compact_k(
    slots: Buf<U32>,
    src_pos: Buf<U32>,
    dst_pos: Buf<U32>,
    mut kept: BufMut<U8>,
    mut out: BufMut<U32>,
    rows: u32,
    row_bytes: u32,
) {
    let col = gid();
    if col == 0 {
        for r in 0..rows {
            out[r as u64] = dst_pos[r as u64];
        }
    }
    if col >= row_bytes || rows == 0 || rows > 64 {
        return;
    }
    let mut saved = [0u32; 64];
    for r in 0..rows {
        let s = slots[r as u64];
        if s != 0xFFFF_FFFFu32 {
            let sr = kept_row(s, src_pos[r as u64]) as u64;
            saved[r as usize] = kept[sr * row_bytes as u64 + col as u64];
        }
    }
    for r in 0..rows {
        let s = slots[r as u64];
        if s != 0xFFFF_FFFFu32 {
            let dr = kept_row(s, dst_pos[r as u64]) as u64;
            kept[dr * row_bytes as u64 + col as u64] = saved[r as usize];
        }
    }
}

/// Stage 1 snapshot read for `rows > 64`.
#[kernel]
fn kv_compact_read_k(
    slots: Buf<U32>,
    src_pos: Buf<U32>,
    kept: Buf<U8>,
    mut scratch: BufMut<U8>,
    rows: u32,
    row_bytes: u32,
) {
    let col = gid();
    if col >= row_bytes {
        return;
    }
    for r in 0..rows {
        let s = slots[r as u64];
        if s != 0xFFFF_FFFFu32 {
            let sr = kept_row(s, src_pos[r as u64]) as u64;
            scratch[r as u64 * row_bytes as u64 + col as u64] =
                kept[sr * row_bytes as u64 + col as u64];
        }
    }
}

/// Stage 2 snapshot write for `rows > 64`.
#[kernel]
fn kv_compact_write_k(
    slots: Buf<U32>,
    dst_pos: Buf<U32>,
    scratch: Buf<U8>,
    mut kept: BufMut<U8>,
    mut out: BufMut<U32>,
    row_bytes: u32,
    rows: u32,
) {
    let c = gid() as u64;
    let stride = row_bytes as u64;
    if c < stride {
        for r in 0..rows {
            let s = slots[r as u64];
            if s != 0xFFFF_FFFFu32 {
                let dr = kept_row(s, dst_pos[r as u64]) as u64;
                kept[dr * stride + c] = scratch[r as u64 * stride + c];
            }
        }
    }
    if c == 0 {
        for r in 0..rows {
            out[r as u64] = dst_pos[r as u64];
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = compact_name(self.stage),
    sizes = [self.s.rows, self.s.row_bytes],
    work = self.s.rows * self.s.row_bytes * if self.stage == 0 { 2 } else { 1 },
    guess = GUESS,
    accepts = compact_accepts,
    emits = compact_emits,
    source = compact_source,
    launches = compact_launches,
)]
struct CpuKvCompact {
    s: CompactSpec,
    /// 0: in-place, 1: read scratch, 2: write scratch.
    stage: u8,
}

fn compact_name(stage: u8) -> &'static str {
    match stage {
        0 => "kv_compact_portable",
        1 => "kv_compact_read_portable",
        _ => "kv_compact_write_portable",
    }
}

fn compact_accepts(k: &CpuKvCompact, input: usize, form: &dyn Stored) -> bool {
    match (k.stage, input) {
        (0, 3) | (1, 2) | (2, 3) => form.name() == k.s.kept_form.name(),
        (2, 2) => form.name() == F32_FORM.name(),
        _ => !form.narrow(),
    }
}

fn compact_emits(k: &CpuKvCompact, form: &dyn Stored) -> bool {
    if k.stage == 1 {
        form.name() == F32_FORM.name()
    } else {
        !form.narrow()
    }
}

fn compact_source(k: &CpuKvCompact) -> Source {
    let (body, prefix) = match k.stage {
        0 => (cpu_kv_compact_k_ir(), "cpu_kv_compact"),
        1 => (kv_compact_read_k_ir(), "kv_compact_read"),
        _ => (kv_compact_write_k_ir(), "kv_compact_write"),
    };
    Source::named(
        kept::attach(body, k.s.kept),
        format!("{prefix}_{}", k.s.kept.name()),
    )
}

fn compact_launches(k: &CpuKvCompact, step: &Step) -> Vec<Launch> {
    let s = &k.s;
    let table = step.kept_for(s.kept, !s.sparse);
    let mut args = match k.stage {
        1 => vec![step.read(0), step.read(1), step.read(2), step.out()],
        _ => vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
        ],
    };
    if let Some(t) = table {
        args.push(t);
    }
    if k.stage == 2 {
        args.extend([Arg::count(s.row_bytes), Arg::count(s.rows)]);
    } else {
        args.extend([Arg::count(s.rows), Arg::count(s.row_bytes)]);
    }
    for v in s.kept.values(s.seqs, s.context) {
        args.push(Arg::count(v as usize));
    }
    vec![Launch {
        args,
        shape: Shape::Line(s.row_bytes.max(1)),
    }]
}

fn propose_cpu_kv_compact(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = match_compact(tree, at, false)?;
    Some(compact_drafts(m, |s, stage| CpuKvCompact { s, stage }))
}

tessera_lower::rule!("cpu_tree_attend", propose_cpu_tree_attend);
tessera_lower::rule!("tree_causal", propose_cpu_tree_causal);
tessera_lower::rule!("cpu_kv_compact", propose_cpu_kv_compact);
