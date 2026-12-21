//! Fused MLA KV-prep and kept-cache scatter in one launch.

use tessera_codegen::kept::{self, Layout};
use tessera_codegen::prelude::*;
use tessera_graph::{DType, Op, Order, Pairs, Stage, View};
use tessera_lower::form::{INT4_FORM, Load as Stored, plain, writable};
use tessera_lower::{Arg, Draft, Kernel, Launch, Needs, Shape, Source, Step, T, Term, Tree};

/// Elements one wide load brings per lane.
const WIDE: u32 = 4;

/// Maximum wide trips cached in registers across passes.
const CACHE_TRIPS: u32 = 8;

/// Per-lane register slots for cached pass-1 latent values.
const CACHE_SLOTS: usize = (CACHE_TRIPS * WIDE) as usize;

/// Whether `form` uses the fused INT4 MLA scatter kernel.
fn is_int4(form: &dyn Stored) -> bool {
    matches!(form.name(), "int4" | "int4_512")
}

/// Whether an intermediate form rounds to BF16 (`None` if unsupported).
fn mid_round_bf16(f: &dyn Stored) -> Option<bool> {
    match f.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

/// Peels matching-form `View::Reshape` layers and returns the inner node.
fn peel_reshapes(tree: &Tree, mut t: T) -> Option<T> {
    let want = tree.node(t).form.name();
    while matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        let next = tree.node(t).args[0];
        if tree.node(next).form.name() != want {
            return None;
        }
        t = next;
    }
    Some(t)
}

/// Cached wide trip count for `latent`, or zero when uncached.
fn cache_trips(latent: usize, lanes: usize) -> u32 {
    let trips = latent.div_ceil(lanes * WIDE as usize);
    if trips <= CACHE_TRIPS as usize {
        trips as u32
    } else {
        0
    }
}

/// Cody-Waite phase mod 2pi for positions under 2^24.
#[kernel]
pub(crate) fn rope_angle(pos: u32, pair: u32, width: u32, turned: u32, theta: f32) -> f32 {
    let turn = 1.0f32 / pow(theta, (2 * pair) as f32 / width as f32);
    let pf = pos as f32;
    let ph = f32::from_bits(pf.to_bits() & 0xffff_f000);
    let th = f32::from_bits(turn.to_bits() & 0xffff_f000);
    let p_hi = pf * turn;
    let p_lo = (((ph * th - p_hi) + ph * (turn - th)) + (pf - ph) * th) + (pf - ph) * (turn - th);
    let k = ((p_hi * 0.159_154_94_f32 + 0.5f32) as u32) as f32;
    let kh = f32::from_bits(k.to_bits() & 0xffff_f000);
    let r = (p_hi - kh * 6.283_203_125_f32) - (k - kh) * 6.283_203_125_f32 + p_lo;
    let phase =
        (r + kh * 1.781_433_8e-5_f32) + (k - kh) * 1.781_433_8e-5_f32 + k * 3.482_206_5e-9_f32;
    if pair < turned { phase } else { 0.0 }
}

/// Whether the next row writes the same kept row.
#[kernel]
fn repeats_next(slots: Buf<U32>, positions: Buf<U32>, row: u32, rows: u32) -> bool {
    let next = row + 1u32;
    next < rows
        && slots[next as u64] == slots[row as u64]
        && positions[next as u64] == positions[row as u64]
}

/// RMS-norms `0..latent`, rotates `latent..latent+rope`, scatters into kept.
#[kernel]
fn kv_scatter(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(w_form)] w: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mrope_pos: Buf<U32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    rows: u32,
    latent: u32,
    rope: u32,
    turned: u32,
    s1: u32,
    s2: u32,
    eps: f32,
    theta: f32,
    #[build] lanes: u32,
    #[build] adjacent: bool,
    #[build] mrope: bool,
    #[build] no_rope: bool,
    #[build] cached: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let row = if lanes != 0 { gid() / lanes } else { gid() };
    if row >= rows || repeats_next(slots, positions, row, rows) {
        return;
    }
    let width = latent + rope;
    let in_at = row as u64 * width as u64;
    let slot = slots[row as u64];
    let pos = positions[row as u64];
    let out_at = kept_row(slot, pos) as u64 * width as u64;
    if lanes != 0 {
        let l = lane();
        let stride = lanes * WIDE;
        let mut vals = [0.0f32; CACHE_SLOTS];
        let mut acc = 0.0f32;
        if cached > 0 {
            for t in (0..cached).unroll(CACHE_TRIPS) {
                let i = l * WIDE + t * stride;
                if i < latent {
                    let v = x.load4(in_at + i as u64);
                    let base = (t * WIDE) as usize;
                    vals[base] = v.x;
                    vals[base + 1] = v.y;
                    vals[base + 2] = v.z;
                    vals[base + 3] = v.w;
                    acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
            }
        } else {
            for i in (l * WIDE..latent).by(stride) {
                let v = x.load4(in_at + i as u64);
                acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        acc = sum32(acc);
        let inv = rsqrt(acc / latent as f32 + eps);
        if cached > 0 {
            for t in (0..cached).unroll(CACHE_TRIPS) {
                let i = l * WIDE + t * stride;
                if i < latent {
                    let g = w.load4(i as u64);
                    let base = (t * WIDE) as usize;
                    let mut o = F32x4::zero();
                    o.x = vals[base] * inv * g.x;
                    o.y = vals[base + 1] * inv * g.y;
                    o.z = vals[base + 2] * inv * g.z;
                    o.w = vals[base + 3] * inv * g.w;
                    out.store4(out_at + i as u64, o);
                }
            }
        } else {
            for i in (l * WIDE..latent).by(stride) {
                let v = x.load4(in_at + i as u64);
                let g = w.load4(i as u64);
                let mut o = F32x4::zero();
                o.x = v.x * inv * g.x;
                o.y = v.y * inv * g.y;
                o.z = v.z * inv * g.z;
                o.w = v.w * inv * g.w;
                out.store4(out_at + i as u64, o);
            }
        }
    } else {
        let mut acc = 0.0f32;
        for i in 0..latent {
            let v = x[in_at + i as u64];
            acc += v * v;
        }
        let inv = rsqrt(acc / latent as f32 + eps);
        for i in 0..latent {
            out[out_at + i as u64] = x[in_at + i as u64] * inv * w[i as u64];
        }
    }
    let rope_in = in_at + latent as u64;
    let rope_out = out_at + latent as u64;
    if no_rope {
        if lanes != 0 {
            let l = lane();
            if rope % WIDE == 0 {
                let stride = lanes * WIDE;
                for i in (l * WIDE..rope).by(stride) {
                    let v = x.load4(rope_in + i as u64);
                    let mut o = F32x4::zero();
                    o.x = v.x;
                    o.y = v.y;
                    o.z = v.z;
                    o.w = v.w;
                    out.store4(rope_out + i as u64, o);
                }
            } else {
                for i in (l..rope).by(lanes) {
                    out[rope_out + i as u64] = x[rope_in + i as u64];
                }
            }
        } else {
            for i in 0..rope {
                out[rope_out + i as u64] = x[rope_in + i as u64];
            }
        }
    } else {
        let pairs = rope / 2;
        let first = if lanes != 0 { lane() } else { 0u32 };
        let step = if lanes != 0 { lanes } else { 1u32 };
        for p in (first..pairs).by(step) {
            let mut rpos = pos;
            if mrope {
                let rem = p % 3;
                let mut axis = 0u32;
                if rem == 1 && p < s1 * 3 {
                    axis = 1u32;
                } else if rem == 2 && p < s2 * 3 {
                    axis = 2u32;
                }
                rpos = mrope_pos[row as u64 * 3 + axis as u64];
            }
            let angle = rope_angle(rpos, p, rope, turned, theta);
            let c = cos(angle);
            let sn = sin(angle);
            let a = if adjacent { 2 * p } else { p };
            let b = if adjacent { a + 1 } else { pairs + p };
            let x0 = x[rope_in + a as u64];
            let x1 = x[rope_in + b as u64];
            out[rope_out + a as u64] = x0 * c - x1 * sn;
            out[rope_out + b as u64] = x0 * sn + x1 * c;
        }
    }
}

/// Build-time flag bits for `kv_scatter_int4`.
const INT4_HAD: u32 = 1;
const INT4_ADJ: u32 = 2;
const INT4_MROPE: u32 = 4;
const INT4_ROUND_NORM: u32 = 8;
const INT4_ROUND_HAD: u32 = 16;

/// Rounds two floats to BF16 with canonical NaNs.
#[kernel]
fn bf16_pair_canon(hi: f32, lo: f32) -> u32 {
    let hb = hi.to_bits();
    let lb = lo.to_bits();
    let h = if (hb & 0x7fff_ffffu32) > 0x7f80_0000u32 {
        f32::from_bits((hb & 0x8000_0000u32) | 0x7fc0_0000u32)
    } else {
        hi
    };
    let l = if (lb & 0x7fff_ffffu32) > 0x7f80_0000u32 {
        f32::from_bits((lb & 0x8000_0000u32) | 0x7fc0_0000u32)
    } else {
        lo
    };
    bf16_pair(h, l)
}

/// Fused RMSNorm, optional Hadamard, INT4 quant, and optional tail.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn kv_scatter_int4(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(w_form)] w: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mrope_pos: Buf<U32>,
    mut out: BufMut<U8>,
    rows: u32,
    turned: u32,
    s1: u32,
    s2: u32,
    eps: f32,
    theta: f32,
    #[build] x_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] lanes: u32,
    #[build] tail: u32,
    #[build] flags: u32,
) {
    let row = gid() / lanes;
    if row >= rows || repeats_next(slots, positions, row, rows) {
        return;
    }
    let l = lane();
    let in_at = row as u64 * if tail > 0u32 { 576u64 } else { 512u64 };
    let slot = slots[row as u64];
    let pos = positions[row as u64];
    let dst_row = kept_row(slot, pos) as u64 * if tail > 0u32 { 416u64 } else { 288u64 };
    let mut vals = [0.0f32; 16];
    let mut acc = 0.0f32;
    for b in (0..4u32).unroll(4) {
        let i = b * 128u32 + l * 4u32;
        let v = x.load4(in_at + i as u64);
        let base = (b * 4u32) as usize;
        vals[base] = v.x;
        vals[base + 1] = v.y;
        vals[base + 2] = v.z;
        vals[base + 3] = v.w;
        acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    acc = sum32(acc);
    let inv = rsqrt(acc / 512.0f32 + eps);
    for b in (0..4u32).unroll(4) {
        let i = b * 128u32 + l * 4u32;
        let g = w.load4(i as u64);
        let base = (b * 4u32) as usize;
        let mut a = vals[base] * inv * g.x;
        let mut c0 = vals[base + 1] * inv * g.y;
        let mut c1 = vals[base + 2] * inv * g.z;
        let mut c2 = vals[base + 3] * inv * g.w;
        if (flags & INT4_ROUND_NORM) != 0u32 {
            let p0 = bf16_pair_canon(c0, a);
            let p1 = bf16_pair_canon(c2, c1);
            a = f32::from_bits(p0 << 16u32);
            c0 = f32::from_bits(p0 & 0xffff_0000u32);
            c1 = f32::from_bits(p1 << 16u32);
            c2 = f32::from_bits(p1 & 0xffff_0000u32);
        }
        if (flags & INT4_HAD) != 0u32 {
            let xy = a + c0;
            let xy_m = a - c0;
            let zw = c1 + c2;
            let zw_m = c1 - c2;
            a = xy + zw;
            c0 = xy_m + zw_m;
            c1 = xy - zw;
            c2 = xy_m - zw_m;
            for level in (0..5u32).unroll(5) {
                let mask = 1u32 << level;
                let upper = (l & mask) != 0u32;
                let oa = shfl_xor(a, mask);
                let ob = shfl_xor(c0, mask);
                let oc = shfl_xor(c1, mask);
                let od = shfl_xor(c2, mask);
                a = if upper { oa - a } else { a + oa };
                c0 = if upper { ob - c0 } else { c0 + ob };
                c1 = if upper { oc - c1 } else { c1 + oc };
                c2 = if upper { od - c2 } else { c2 + od };
            }
            let hsc = rsqrt(128.0f32);
            a = a * hsc;
            c0 = c0 * hsc;
            c1 = c1 * hsc;
            c2 = c2 * hsc;
            if (flags & INT4_ROUND_HAD) != 0u32 {
                let p0 = bf16_pair_canon(c0, a);
                let p1 = bf16_pair_canon(c2, c1);
                a = f32::from_bits(p0 << 16u32);
                c0 = f32::from_bits(p0 & 0xffff_0000u32);
                c1 = f32::from_bits(p1 << 16u32);
                c2 = f32::from_bits(p1 & 0xffff_0000u32);
            }
        }
        let mut neg_lo = max(max(max(-a, -c0), max(-c1, -c2)), 0.0f32);
        let mut hi = max(max(max(a, c0), max(c1, c2)), 0.0f32);
        neg_lo = max(neg_lo, shfl_xor(neg_lo, 1u32));
        hi = max(hi, shfl_xor(hi, 1u32));
        neg_lo = max(neg_lo, shfl_xor(neg_lo, 2u32));
        hi = max(hi, shfl_xor(hi, 2u32));
        neg_lo = max(neg_lo, shfl_xor(neg_lo, 4u32));
        hi = max(hi, shfl_xor(hi, 4u32));
        let raw = if neg_lo >= hi {
            max(neg_lo / 8.0f32, hi / 7.0f32)
        } else {
            -max(hi / 8.0f32, neg_lo / 7.0f32)
        };
        let s_bits = to_f16(raw);
        let scale = s_bits.f16(0u32);
        let inv_s = if scale == 0.0f32 {
            0.0f32
        } else {
            1.0f32 / scale
        };
        let q0 = clamp(a * inv_s + 8.5f32, 0.0f32, 15.0f32) as u32;
        let q1 = clamp(c0 * inv_s + 8.5f32, 0.0f32, 15.0f32) as u32;
        let q2 = clamp(c1 * inv_s + 8.5f32, 0.0f32, 15.0f32) as u32;
        let q3 = clamp(c2 * inv_s + 8.5f32, 0.0f32, 15.0f32) as u32;
        let c_at = dst_row + b as u64 * 64u64 + l as u64 * 2u64;
        out[c_at] = (q0 & 0xfu32) | ((q1 & 0xfu32) << 4u32);
        out[c_at + 1u64] = (q2 & 0xfu32) | ((q3 & 0xfu32) << 4u32);
        if (l & 7u32) == 0u32 {
            let grp = b * 4u32 + (l >> 3u32);
            let s_at = dst_row + 256u64 + grp as u64 * 2u64;
            out[s_at] = s_bits & 0xffu32;
            out[s_at + 1u64] = (s_bits >> 8u32) & 0xffu32;
        }
    }
    // Tail mode: 0 none, 1 unrotated copy, 2 rotary.
    if tail > 0u32 {
        if tail == 1u32 {
            let ia = 2u32 * l;
            let x0 = x[in_at + 512u64 + ia as u64];
            let x1 = x[in_at + 512u64 + ia as u64 + 1u64];
            let p = bf16_pair(x1, x0);
            let r_dst = dst_row + 288u64 + ia as u64 * 2u64;
            out[r_dst] = p & 0xffu32;
            out[r_dst + 1u64] = (p >> 8u32) & 0xffu32;
            out[r_dst + 2u64] = (p >> 16u32) & 0xffu32;
            out[r_dst + 3u64] = (p >> 24u32) & 0xffu32;
        } else {
            let mut rpos = pos;
            if (flags & INT4_MROPE) != 0u32 {
                let rem = l % 3u32;
                let mut axis = 0u32;
                if rem == 1u32 && l < s1 * 3u32 {
                    axis = 1u32;
                } else if rem == 2u32 && l < s2 * 3u32 {
                    axis = 2u32;
                }
                rpos = mrope_pos[row as u64 * 3u64 + axis as u64];
            }
            let angle = rope_angle(rpos, l, 64u32, turned, theta);
            let c = cos(angle);
            let sn = sin(angle);
            let ia = if (flags & INT4_ADJ) != 0u32 {
                2u32 * l
            } else {
                l
            };
            let ib = if (flags & INT4_ADJ) != 0u32 {
                ia + 1u32
            } else {
                32u32 + l
            };
            let x0 = x[in_at + 512u64 + ia as u64];
            let x1 = x[in_at + 512u64 + ib as u64];
            let y0 = x0 * c - x1 * sn;
            let y1 = x0 * sn + x1 * c;
            if (flags & INT4_ADJ) != 0u32 {
                let p = bf16_pair(y1, y0);
                let r_dst = dst_row + 288u64 + ia as u64 * 2u64;
                out[r_dst] = p & 0xffu32;
                out[r_dst + 1u64] = (p >> 8u32) & 0xffu32;
                out[r_dst + 2u64] = (p >> 16u32) & 0xffu32;
                out[r_dst + 3u64] = (p >> 24u32) & 0xffu32;
            } else {
                let pa = bf16_pair(0.0f32, y0);
                let pb = bf16_pair(0.0f32, y1);
                let ra = dst_row + 288u64 + ia as u64 * 2u64;
                let rb = dst_row + 288u64 + ib as u64 * 2u64;
                out[ra] = pa & 0xffu32;
                out[ra + 1u64] = (pa >> 8u32) & 0xffu32;
                out[rb] = pb & 0xffu32;
                out[rb + 1u64] = (pb >> 8u32) & 0xffu32;
            }
        }
    }
}

/// Fused MLA KV norm, rotary key, and kept scatter.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.lanes != 0 { "mla_kv_scatter" } else { "mla_kv_scatter_plain" },
    order = if self.lanes != 0 { Order::PerConfig } else { Order::Fixed },
    sizes = [self.rows, self.latent, self.rope],
    work = self.rows * (self.latent + self.rope + usize::from(self.lanes == 0)),
    needs = if self.lanes != 0 { Needs::lanes(self.group) } else { Needs::default() },
    accepts = crate::pair_accepts([self.x_form, self.w_form], input, form),
    emits = form.name() == self.out_form.name(),
    source = kv_source,
    launches = kv_launches,
    shape = Shape::Line(self.rows * self.lanes.max(1)),
)]
pub(crate) struct KvScatter {
    pub rows: usize,
    pub latent: usize,
    pub rope: usize,
    pub turned: usize,
    pub eps: f32,
    pub theta: f32,
    pub slots: usize,
    pub context: usize,
    /// Lanes per row, or zero for one thread.
    pub lanes: usize,
    /// Device SIMD group width (multiple of `lanes`).
    pub group: usize,
    pub adjacent: bool,
    pub mrope: bool,
    pub no_rope: bool,
    pub hadamard: bool,
    pub round_norm: bool,
    pub round_had: bool,
    pub s1: usize,
    pub s2: usize,
    pub kept: &'static dyn Layout,
    pub sparse: bool,
    pub x_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

fn kv_source(k: &KvScatter) -> Source {
    let pair = if k.no_rope {
        "n"
    } else if k.adjacent {
        "a"
    } else {
        "h"
    };
    let mr = if k.mrope { "_m" } else { "" };
    if is_int4(k.out_form) {
        let has_tail = k.out_form.name() == "int4";
        let tail = if !has_tail {
            0
        } else if k.no_rope {
            1
        } else {
            2
        };
        let flags = if k.hadamard { INT4_HAD } else { 0 }
            | if k.adjacent { INT4_ADJ } else { 0 }
            | if k.mrope { INT4_MROPE } else { 0 }
            | if k.round_norm { INT4_ROUND_NORM } else { 0 }
            | if k.round_had { INT4_ROUND_HAD } else { 0 };
        let body = kept::attach(
            kv_scatter_int4_ir(k.x_form, k.w_form, k.lanes as u32, tail, flags),
            k.kept,
        );
        let had = if k.hadamard { "_wht" } else { "" };
        let entry = if has_tail {
            format!(
                "plan_mla_kv_i4_{pair}{mr}{had}_{}_{}_{}",
                k.kept.name(),
                k.x_form.name(),
                k.w_form.name(),
            )
        } else {
            let rn = if k.round_norm { "_rn" } else { "" };
            let rh = if k.round_had { "_rh" } else { "" };
            format!(
                "plan_mla_kv_i4_512{had}{rn}{rh}_{}_{}_{}",
                k.kept.name(),
                k.x_form.name(),
                k.w_form.name(),
            )
        };
        return Source::named(body, entry);
    }
    let cached = match k.lanes {
        0 => 0,
        lanes => cache_trips(k.latent, lanes),
    };
    let body = kept::attach(
        kv_scatter_ir(
            k.lanes as u32,
            k.adjacent,
            k.mrope,
            k.no_rope,
            cached,
            k.x_form,
            k.w_form,
            k.out_form,
        ),
        k.kept,
    );
    let mode = if k.lanes != 0 { "l" } else { "p" };
    let tag = if cached > 0 {
        format!("_c{cached}")
    } else {
        String::new()
    };
    let entry = format!(
        "plan_mla_kv_{mode}_{pair}{mr}{tag}_{}_{}_{}_{}",
        k.kept.name(),
        k.x_form.name(),
        k.w_form.name(),
        k.out_form.name(),
    );
    Source::named(body, entry)
}

fn kv_launches(k: &KvScatter, step: &Step) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.out(),
    ];
    args.extend(step.kept_for(k.kept, !k.sparse));
    if is_int4(k.out_form) {
        args.extend([k.rows, k.turned, k.s1, k.s2].map(Arg::count));
    } else {
        args.extend([k.rows, k.latent, k.rope, k.turned, k.s1, k.s2].map(Arg::count));
    }
    args.push(Arg::value(&k.eps));
    args.push(Arg::value(&k.theta));
    args.extend(crate::kept_args(k.kept, k.slots, k.context));
    let shape = k.shape().expect("a line");
    vec![Launch { args, shape }]
}

/// Checks a last-axis slice of `parent` starting at `want_start`.
fn last_slice(tree: &Tree, t: T, want_start: usize) -> Option<(T, usize)> {
    let node = tree.node(t);
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &node.term else {
        return None;
    };
    let parent = node.args[0];
    let rank = tree.node(parent).shape.len();
    if *axis as usize + 1 != rank {
        return None;
    }
    let off = start.value(&tree.g.dims, &|n| tree.size(n))? as usize;
    if off != want_start {
        return None;
    }
    let width = *node.shape.last()?;
    Some((parent, width))
}

/// Matches NoPE 512-wide INT4 MLA prep into kept.
fn find_int4_512(
    tree: &Tree,
    at: T,
    kept_meta: (&'static dyn Layout, usize, bool),
    args: [T; 3],
) -> Option<(KvScatter, [T; 5])> {
    let (kept, context, sparse) = kept_meta;
    let [src, slots, positions] = args;
    let node = tree.node(at);
    let src = peel_reshapes(tree, src)?;
    let (norm_t, hadamard, round_had) = match tree.node(src).term {
        Term::Stage(Stage::Hadamard { block: 128 }) if !tree.root(src) => {
            let round_had = mid_round_bf16(tree.node(src).form)?;
            let inner = peel_reshapes(tree, tree.node(src).args[0])?;
            (inner, true, round_had)
        }
        _ => (src, false, false),
    };
    let norm_node = tree.node(norm_t);
    let Term::Stage(Stage::RmsNorm { eps }) = norm_node.term else {
        return None;
    };
    let round_norm = mid_round_bf16(norm_node.form)?;
    let [kv_src, norm_w] = norm_node.args[..] else {
        return None;
    };
    let lanes = tessera_lower::module::LANES;
    if !tree.lanes.is_multiple_of(lanes) {
        return None;
    }
    let kv_node = tree.node(kv_src);
    if norm_node.shape.last() != Some(&512)
        || kv_node.shape.last() != Some(&512)
        || tree.elements(kv_src) != tree.elements(norm_t)
        || node.shape[2..].iter().product::<usize>() != 512
        || tree.elements(norm_w) != 512
        || !kv_node.form.dtype().is_float()
        || !tree.node(norm_w).form.dtype().is_float()
        || !node.form.dtype().is_float()
    {
        return None;
    }
    let rows = tree.elements(kv_src) / 512;
    if rows == 0 || tree.elements(slots) != rows || tree.elements(positions) != rows {
        return None;
    }
    let kv = KvScatter {
        rows,
        latent: 512,
        rope: 0,
        turned: 0,
        eps,
        theta: 0.0,
        slots: node.shape[0],
        context,
        lanes,
        group: tree.lanes,
        adjacent: true,
        mrope: false,
        no_rope: true,
        hadamard,
        round_norm,
        round_had,
        s1: 0,
        s2: 0,
        kept,
        sparse,
        x_form: plain(kv_node.form),
        w_form: plain(tree.node(norm_w).form),
        out_form: tessera_codegen::form::INT4_512_FORM,
    };
    Some((kv, [kv_src, norm_w, slots, positions, positions]))
}

/// Matches MLA KV-prep concatenated and appended to a kept cache.
fn find_site(tree: &Tree, at: T) -> Option<(KvScatter, [T; 5])> {
    let node = tree.node(at);
    let Term::Op(Op::Append(index)) = node.term else {
        return None;
    };
    let (_, kept, context) = tree.kept_layout(index)?;
    let [mut src, slots, positions] = node.args[..] else {
        return None;
    };
    if tree.node(slots).form.dtype() != DType::U32
        || tree.node(positions).form.dtype() != DType::U32
    {
        return None;
    }
    if node.form.name() == "int4_512" {
        return find_int4_512(
            tree,
            at,
            (kept, context, tree.is_sparse_kept(index)),
            [src, slots, positions],
        );
    }
    while matches!(tree.node(src).term, Term::Op(Op::View(View::Reshape(_)))) {
        src = tree.node(src).args[0];
    }
    let joined = tree.node(src);
    if joined.term != Term::Op(Op::View(View::Concat)) {
        return None;
    }
    let [left_t, right_t] = joined.args[..] else {
        return None;
    };
    let (left_t, hadamard) = match tree.node(left_t).term {
        Term::Stage(Stage::Hadamard { block: 128 }) if !tree.root(left_t) => {
            (tree.node(left_t).args[0], true)
        }
        _ => (left_t, false),
    };
    let is_int4 = node.form.name() == "int4";
    if hadamard && !is_int4 {
        return None;
    }
    let left = tree.node(left_t);
    let Term::Stage(Stage::RmsNorm { eps }) = left.term else {
        return None;
    };
    let [left_slice, norm_w] = left.args[..] else {
        return None;
    };
    let (kv_src, latent) = last_slice(tree, left_slice, 0)?;
    let right = tree.node(right_t);
    let (no_rope, theta, pairs, turned, mrope, sections, right_slice, rope_pos) = match right.term {
        Term::Stage(Stage::Rope {
            theta,
            pairs,
            turned,
        }) => {
            let [right_slice, rope_pos] = right.args[..] else {
                return None;
            };
            if rope_pos != positions {
                return None;
            }
            (
                false,
                theta,
                pairs,
                turned,
                false,
                [0, 0, 0],
                right_slice,
                rope_pos,
            )
        }
        Term::Stage(Stage::Mrope {
            theta,
            sections,
            interleaved: true,
            pairs,
        }) => {
            let [right_slice, rope_pos] = right.args[..] else {
                return None;
            };
            let pos_node = tree.node(rope_pos);
            if pos_node.form.dtype() != DType::U32 || pos_node.shape.last() != Some(&3) {
                return None;
            }
            (
                false,
                theta,
                pairs,
                None,
                true,
                sections,
                right_slice,
                rope_pos,
            )
        }
        _ => (
            true,
            0.0,
            Pairs::Adjacent,
            None,
            false,
            [0, 0, 0],
            right_t,
            positions,
        ),
    };
    let (kv_src2, rope) = last_slice(tree, right_slice, latent)?;
    if kv_src != kv_src2 || latent == 0 || rope == 0 || (!no_rope && !rope.is_multiple_of(2)) {
        return None;
    }
    if is_int4 && (latent != 512 || rope != 64) {
        return None;
    }
    // Int4 shuffles stay within 32 lanes per row.
    let lanes = match is_int4 {
        true => tessera_lower::module::LANES,
        false => tree.lanes,
    };
    if !tree.lanes.is_multiple_of(lanes) {
        return None;
    }
    let width = latent + rope;
    let kv_node = tree.node(kv_src);
    if kv_node.shape.last() != Some(&width)
        || node.shape[2..].iter().product::<usize>() != width
        || !kv_node.form.dtype().is_float()
        || !tree.node(norm_w).form.dtype().is_float()
        || !node.form.dtype().is_float()
    {
        return None;
    }
    let rows = tree.elements(kv_src) / width;
    let want_rpos = if mrope { rows * 3 } else { rows };
    if rows == 0
        || tree.elements(slots) != rows
        || tree.elements(positions) != rows
        || tree.elements(rope_pos) != want_rpos
    {
        return None;
    }
    let kv = KvScatter {
        rows,
        latent,
        rope,
        turned: turned.map_or(rope / 2, |t| t as usize),
        eps,
        theta,
        slots: node.shape[0],
        context,
        lanes,
        group: tree.lanes,
        adjacent: pairs == Pairs::Adjacent,
        mrope,
        no_rope,
        hadamard,
        round_norm: false,
        round_had: false,
        s1: sections[1] as usize,
        s2: sections[2] as usize,
        kept,
        sparse: tree.is_sparse_kept(index),
        x_form: plain(kv_node.form),
        w_form: plain(tree.node(norm_w).form),
        out_form: if is_int4 {
            INT4_FORM
        } else {
            writable(node.form)
        },
    };
    Some((kv, [kv_src, norm_w, slots, positions, rope_pos]))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (kv, reads) = find_site(tree, at)?;
    let out = kv.rows * (kv.latent + kv.rope);
    let mut drafts = Vec::new();
    let aligned = kv.latent.is_multiple_of(WIDE as usize) && kv.rope.is_multiple_of(WIDE as usize);
    if aligned {
        drafts.push(Draft::new(kv, reads, out).choice(0));
    }
    if !is_int4(kv.out_form) {
        let plain = KvScatter { lanes: 0, ..kv };
        drafts.push(Draft::new(plain, reads, out).choice(1));
    }
    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("mla_kv_scatter", propose);
