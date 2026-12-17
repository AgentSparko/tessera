//! Shared-softmax MQA attention kernel for hierarchical compressed attention (HCA).

use crate::pool::step_name;
use crate::{kept_source, push_kept_vals};
use tessera_codegen::kept::Layout;
use tessera_codegen::prelude::*;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Extent, Kernel, Launch, Load, Ops, Shape, Source, Step, ZoneKind};

pub(crate) const ATTN_THREADS: u32 = 256;
pub(crate) const ATTN_STEPS: u32 = 8;
pub(crate) const ATTN_HALF: u32 = 128;

/// Picks how many Q heads share each KV read.
pub(crate) fn head_group(heads: usize, rows_most: usize) -> usize {
    if heads >= 8 && rows_most >= 4 {
        8
    } else if heads >= 4 {
        4
    } else {
        1
    }
}

/// Generates a shared-softmax MQA kernel with custom KV fetch logic.
macro_rules! mqa_attend_kernel {
    (
        fn $name:ident < const $ragged:ident : bool $(, const $cg:ident : $cg_ty:ty )* >,
        mid_bufs: [ $( $(#[$mb_attr:meta])* $mb:ident : Buf<$mb_ty:ty> ),* ],
        mid_u32: [ $( $mu:ident ),* ],
        extra_build: [ $( $eb:ident ),* ],
        extra_forms: [ $( $ef:ident ),* ],
        vars: (
            $swa:ident, $seqs:ident, $ctx:ident, $ratio:ident, $window:ident, $dim:ident,
            $row:ident, $s:ident, $p:ident, $d0:ident, $d1:ident,
            $idx:ident, $valid:ident, $kv0:ident, $kv1:ident
        ),
        setup: { $($setup:tt)* },
        count: { $($count:tt)* },
        fetch: { $($fetch:tt)* } $(,)?
    ) => {
        #[kernel]
        #[allow(clippy::too_many_arguments)]
        fn $name<const $ragged: bool $(, const $cg: $cg_ty)*>(
            #[form(q_form)] q: Buf<Dyn>,
            #[form(swa_form)] $swa: Buf<Dyn>,
            $( $(#[$mb_attr])* $mb: Buf<$mb_ty>, )*
            sinks: Buf<F32>,
            slots: Buf<U32>,
            positions: Buf<U32>,
            #[form(out_form)] mut out: BufMut<Dyn>,
            $seqs: u32,
            total_rows: u32,
            $ctx: u32,
            $( $mu: u32, )*
            heads: u32,
            head_groups: u32,
            #[build] $ratio: u32,
            #[build] $window: u32,
            $( #[build] $eb: u32, )*
            #[build] $dim: u32,
            #[build] hg: usize,
            scale: f32,
            #[build] q_form: &'static dyn Stored,
            #[build] swa_form: &'static dyn Stored,
            $( #[build] $ef: &'static dyn Stored, )*
            #[build] out_form: &'static dyn Stored,
        ) {
            let group = gid() / crate::attend::ATTN_THREADS;
            let limit = if $ragged { total_rows } else { $seqs * $ctx };
            let $row = group / head_groups;
            if $row >= limit {
                return;
            }
            let h0 = (group % head_groups) * hg as u32;
            let $d0 = lid();
            let $d1 = $d0 + crate::attend::ATTN_THREADS;
            let $s = if $ragged { slots[$row as u64] } else { $row / $ctx };
            let $p = if $ragged {
                positions[$row as u64]
            } else {
                $row % $ctx
            };
            let in_bounds = !$ragged || ($s < $seqs && $p < $ctx);
            let mut q_lo = local::<f32>(hg);
            let mut q_hi = local::<f32>(hg);
            let mut o_lo = local::<f32>(hg);
            let mut o_hi = local::<f32>(hg);
            let mut best = local::<f32>(hg);
            let mut denom = local::<f32>(hg);
            for h in (0..hg as u32).unroll(hg as u32) {
                let qh = h0 + h;
                let hi = h as usize;
                o_lo[hi] = 0.0f32;
                o_hi[hi] = 0.0f32;
                denom[hi] = 1.0f32;
                if in_bounds && qh < heads {
                    let base = ($row as u64 * heads as u64 + qh as u64) * $dim as u64;
                    q_lo[hi] = if $d0 < $dim {
                        q[base + $d0 as u64]
                    } else {
                        0.0f32
                    };
                    q_hi[hi] = if $d1 < $dim {
                        q[base + $d1 as u64]
                    } else {
                        0.0f32
                    };
                    best[hi] = sinks[qh as u64];
                } else {
                    q_lo[hi] = 0.0f32;
                    q_hi[hi] = 0.0f32;
                    best[hi] = 0.0f32;
                }
            }

            let mut red = shared::<f32>(hg as u32 * crate::attend::ATTN_THREADS);
            if in_bounds {
                $($setup)*
                for $idx in 0..($($count)*) {
                    let mut $valid = true;
                    let mut $kv0 = 0.0f32;
                    let mut $kv1 = 0.0f32;
                    $($fetch)*
                    if $valid {
                        for h in (0..hg as u32).unroll(hg as u32) {
                            let hi = h as usize;
                            red[h * crate::attend::ATTN_THREADS + $d0] =
                                q_lo[hi] * $kv0 + q_hi[hi] * $kv1;
                        }
                        barrier();
                        let mut span = crate::attend::ATTN_HALF;
                        for _step in 0..crate::attend::ATTN_STEPS {
                            if $d0 < span {
                                for h in (0..hg as u32).unroll(hg as u32) {
                                    let b = h * crate::attend::ATTN_THREADS + $d0;
                                    red[b] += red[b + span];
                                }
                            }
                            span = span >> 1;
                            barrier();
                        }
                        for h in (0..hg as u32).unroll(hg as u32) {
                            let hi = h as usize;
                            let logit = red[h * crate::attend::ATTN_THREADS] * scale;
                            let next_m = max(best[hi], logit);
                            let w_old = exp(best[hi] - next_m);
                            let w_new = exp(logit - next_m);
                            best[hi] = next_m;
                            denom[hi] = denom[hi] * w_old + w_new;
                            o_lo[hi] = o_lo[hi] * w_old + w_new * $kv0;
                            o_hi[hi] = o_hi[hi] * w_old + w_new * $kv1;
                        }
                        barrier();
                    }
                }
            }

            for h in (0..hg as u32).unroll(hg as u32) {
                let qh = h0 + h;
                if qh < heads {
                    let hi = h as usize;
                    let inv = if in_bounds && denom[hi] > 0.0 {
                        1.0 / denom[hi]
                    } else {
                        0.0
                    };
                    let base = ($row as u64 * heads as u64 + qh as u64) * $dim as u64;
                    if $d0 < $dim {
                        out[base + $d0 as u64] = o_lo[hi] * inv;
                    }
                    if $d1 < $dim {
                        out[base + $d1 as u64] = o_hi[hi] * inv;
                    }
                }
            }
        }
    };
}
pub(crate) use mqa_attend_kernel;

mqa_attend_kernel! {
    fn hca_attend<const RAGGED: bool>,
    mid_bufs: [comp: Buf<F32>],
    mid_u32: [max_blocks, comp_stride],
    extra_build: [],
    extra_forms: [],
    vars: (swa, seqs, ctx, ratio, window, dim, _row, s, p, d0, d1, idx, _valid, kv0, kv1),
    setup: {
        let raw_comp = (p + 1) / ratio;
        let n_comp = if raw_comp < max_blocks {
            raw_comp
        } else {
            max_blocks
        };
        let lo = if p + 1 > window { p + 1 - window } else { 0 };
        let n_swa = p + 1 - lo;
        let comp_base = s as u64 * comp_stride as u64 * dim as u64;
    },
    count: { n_comp + n_swa },
    fetch: {
        let is_comp = idx < n_comp;
        let t = if is_comp { 0u32 } else { lo + (idx - n_comp) };
        let k_off = if is_comp {
            comp_base + idx as u64 * dim as u64
        } else if RAGGED {
            kept_row(s, t) as u64 * dim as u64
        } else {
            (s as u64 * ctx as u64 + t as u64) * dim as u64
        };
        if d0 < dim {
            kv0 = if is_comp {
                comp[k_off + d0 as u64]
            } else {
                swa[k_off + d0 as u64]
            };
        }
        if d1 < dim {
            kv1 = if is_comp {
                comp[k_off + d1 as u64]
            } else {
                swa[k_off + d1 as u64]
            };
        }
    }
}

/// Shared-softmax MQA HCA attention step.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.spec.name(["hca_attend", "hca_attend_rows", "cpu_hca_attend", "cpu_hca_attend_rows"]),
    sizes = [self.spec.seqs, self.spec.total_rows.most(), self.spec.heads, self.spec.dim],
    work = self.spec.total_rows.most() * self.spec.heads * self.spec.dim,
    runs_on = self.spec.zone,
    accepts = attn_accepts,
    emits = attn_emits,
    source = attn_source(self),
    launches = attn_launches,
    shape = Shape::grid((self.spec.groups().max(1), 1), ATTN_THREADS as usize),
    load = attn_load,
    load_key = tessera_lower::load_key((self.spec.key(), self.max_blocks, self.comp_stride, self.ratio, self.window)),
    unproven,
)]
pub(crate) struct HcaAttendStep {
    pub(crate) spec: AttendSpec,
    pub(crate) max_blocks: usize,
    pub(crate) comp_stride: usize,
    pub(crate) ratio: usize,
    pub(crate) window: usize,
}

fn attn_emits(k: &HcaAttendStep, form: &dyn Stored) -> bool {
    k.spec.emits(form)
}

fn attn_accepts(k: &HcaAttendStep, input: usize, form: &dyn Stored) -> bool {
    k.spec
        .accepts(input, form, &["f32", "f32"], false, k.spec.ragged)
}

fn attn_source(k: &HcaAttendStep) -> Source {
    let [r, w, d] = [k.ratio as u32, k.window as u32, k.spec.dim as u32];
    let s = &k.spec;
    let raw = if s.ragged {
        hca_attend_ir::<true>(r, w, d, s.hg, s.q_form, s.swa_form, s.out_form)
    } else {
        hca_attend_ir::<false>(r, w, d, s.hg, s.q_form, s.swa_form, s.out_form)
    };
    let mode = if s.ragged { "rows" } else { "seq" };
    kept_source(
        raw,
        s.ragged,
        s.kept,
        format!("plan_hca_attend_{mode}_g{}", s.hg),
        &[s.q_form, s.swa_form, s.out_form],
        &[r, w, d],
    )
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AttendSpec {
    pub(crate) zone: ZoneKind,
    pub(crate) ragged: bool,
    pub(crate) kept: &'static dyn Layout,
    pub(crate) sparse: bool,
    pub(crate) seqs: usize,
    pub(crate) total_rows: Extent,
    pub(crate) live_ctx: Extent,
    pub(crate) context: usize,
    pub(crate) heads: usize,
    pub(crate) hg: usize,
    pub(crate) dim: usize,
    pub(crate) scale: f32,
    pub(crate) q_form: &'static dyn Stored,
    pub(crate) swa_form: &'static dyn Stored,
    pub(crate) out_form: &'static dyn Stored,
}

impl AttendSpec {
    pub(crate) fn name(&self, names: [&'static str; 4]) -> &'static str {
        step_name(self.zone, self.ragged, names)
    }

    pub(crate) fn emits(&self, form: &dyn Stored) -> bool {
        form.name() == self.out_form.name()
    }

    pub(crate) fn accepts(
        &self,
        input: usize,
        form: &dyn Stored,
        mid: &[&str],
        ragged_only_slots: bool,
        has_dep: bool,
    ) -> bool {
        let sl = 2 + mid.len();
        if input == 0 {
            form.name() == self.q_form.name()
        } else if input == 1 {
            form.name() == self.swa_form.name()
        } else if input < sl {
            form.name() == mid[input - 2]
        } else if input == sl || input == sl + 1 {
            if ragged_only_slots {
                self.ragged && form.name() == "u32"
            } else {
                !self.ragged || form.name() == "u32"
            }
        } else if input == sl + 2 {
            has_dep && form.name() == "f32"
        } else {
            false
        }
    }

    pub(crate) fn key(&self) -> impl std::hash::Hash + '_ {
        (
            (
                self.ragged,
                self.seqs,
                self.total_rows,
                self.live_ctx,
                self.context,
                self.heads,
                self.hg,
                self.dim,
                self.sparse,
            ),
            (
                self.kept.name(),
                self.q_form.name(),
                self.swa_form.name(),
                self.out_form.name(),
            ),
        )
    }

    pub(crate) fn head_groups(&self) -> usize {
        self.heads.div_ceil(self.hg)
    }

    pub(crate) fn groups(&self) -> usize {
        self.total_rows.most() * self.head_groups()
    }

    pub(crate) fn launch(
        &self,
        step: &Step,
        n_base: usize,
        dummy: usize,
        mid: &[usize],
    ) -> Vec<Launch> {
        let mut args: Vec<Arg> = (0..n_base).map(|i| step.read(i)).collect();
        let (sl, pos) = if self.ragged {
            (step.read(n_base), step.read(n_base + 1))
        } else {
            (step.read(dummy), step.read(dummy))
        };
        args.extend([sl, pos, step.out()]);
        if self.ragged {
            args.extend(step.kept_for(self.kept, !self.sparse));
        }
        args.extend([
            Arg::count(self.seqs),
            Arg::size(self.total_rows),
            Arg::size(self.live_ctx),
        ]);
        args.extend(mid.iter().map(|&v| Arg::count(v)));
        args.extend([
            Arg::count(self.heads),
            Arg::count(self.head_groups()),
            Arg::value(&self.scale),
        ]);
        push_kept_vals(&mut args, self.ragged, self.kept, self.seqs, self.context);
        let shape = Shape::grid((self.groups().max(1), 1), ATTN_THREADS as usize);
        vec![Launch { args, shape }]
    }

    pub(crate) fn load(&self, keys: f64, trip: Ops) -> Option<Load> {
        let rows = self.total_rows.most() as f64;
        let bytes = rows * self.head_groups() as f64 * keys * self.dim as f64 * 4.0;
        Some(Load {
            threads: self.groups().max(1) * ATTN_THREADS as usize,
            group: ATTN_THREADS as usize,
            trips: keys,
            trip,
            reads: vec![bytes],
            written: rows * self.heads as f64 * self.dim as f64 * 4.0,
            ..Default::default()
        })
    }
}

fn attn_launches(k: &HcaAttendStep, step: &Step) -> Vec<Launch> {
    k.spec.launch(step, 4, 0, &[k.max_blocks, k.comp_stride])
}

fn attn_load(k: &HcaAttendStep, _: usize) -> Option<Load> {
    k.spec
        .load((k.max_blocks + k.window) as f64, Ops::default())
}
