//! CPU reference lowering rules for tree-topology KDA and conv ops.

use crate::{match_conv, match_kda};
use tessera_codegen::prelude::*;
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Keeping, Kernel, KernelRef, Launch, Shape, Step, T, Tree, ZoneKind,
    small, source,
};

/// CPU tree-topology KDA/GDN recurrence with 5-slot COW buffer.
#[kernel]
fn cpu_tree_kda_body(
    #[build] width: u32,
    #[build] key_width: u32,
    #[build] kv_heads: u32,
    #[build] heads: u32,
    #[build] decay_step: u32,
    #[build] decay_stride: u32,
    mut out: BufMut<F32>,
    mut keep: BufMut<F32>,
    state: Buf<F32>,
    q: Buf<F32>,
    k: Buf<F32>,
    v: Buf<F32>,
    decay: Buf<F32>,
    rate: Buf<F32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    parents: Buf<U32>,
    store: u32,
    rows: u32,
    max_rows: u32,
    jobs: u32,
    scale: f32,
) {
    if gid() >= jobs {
        return;
    }
    let j = gid() % width;
    let sh = gid() / width;
    let s = sh / heads;
    let h = sh % heads;
    let kh = h / (heads / kv_heads);
    let base = sh as u64 * key_width as u64 * width as u64 + j as u64;
    let mut col = [0.0f32; 128];
    let mut cow = [0.0f32; 640];
    let mut rem = [0u32; 64];
    let mut nslot = [255u32; 64];
    for idx in 0u32..64u32 {
        rem[idx as usize] = 0u32;
        nslot[idx as usize] = 255u32;
    }
    let cap = if rows < max_rows { rows } else { max_rows };
    let lim = if cap < 64u32 { cap } else { 64u32 };
    let mut act_lo = 0u32;
    let mut act_hi = 0u32;
    for r in 0u32..lim {
        if slots[r as u64] == s {
            let p = parents[r as u64];
            let mut ok = 0u32;
            if p == 0xffff_ffffu32 {
                ok = 1u32;
            } else if p < r {
                let pa = if p < 32u32 {
                    (act_lo >> p) & 1u32
                } else {
                    (act_hi >> (p - 32u32)) & 1u32
                };
                if pa != 0u32 {
                    ok = 1u32;
                    rem[p as usize] += 1u32;
                }
            }
            if ok != 0u32 {
                if r < 32u32 {
                    act_lo = act_lo | (1u32 << r);
                } else {
                    act_hi = act_hi | (1u32 << (r - 32u32));
                }
            }
        }
    }
    let seqs = jobs / (heads * width);
    let mut free_mask = 31u32;
    let mut prev = 0xffff_ffffu32;
    let mut loaded = 0u32;
    for r in 0u32..lim {
        let r_slot = slots[r as u64];
        let r_act = if r < 32u32 {
            (act_lo >> r) & 1u32
        } else {
            (act_hi >> (r - 32u32)) & 1u32
        };
        if r_slot != s {
            if s == 0u32 && r_slot >= seqs {
                out[(r as u64 * heads as u64 + h as u64) * width as u64 + j as u64] = 0.0f32;
            }
        } else if r_act == 0u32 {
            out[(r as u64 * heads as u64 + h as u64) * width as u64 + j as u64] = 0.0f32;
        } else {
            let p = parents[r as u64];
            let has_p = p < r;
            if !has_p {
                if prev != 0xffff_ffffu32
                    && rem[prev as usize] > 0u32
                    && nslot[prev as usize] == 255u32
                {
                    let mut sv = 255u32;
                    for sl in 0u32..5u32 {
                        if sv == 255u32 && ((free_mask >> sl) & 1u32) != 0u32 {
                            sv = sl;
                        }
                    }
                    if sv < 5u32 {
                        free_mask = free_mask ^ (1u32 << sv);
                        nslot[prev as usize] = sv;
                        for i in 0u32..key_width {
                            cow[(sv * 128u32 + i) as usize] = col[i as usize];
                        }
                    }
                }
                if positions[r as u64] == 0u32 {
                    for i in 0u32..key_width {
                        col[i as usize] = 0.0f32;
                    }
                } else {
                    for i in 0u32..key_width {
                        col[i as usize] = state[base + i as u64 * width as u64];
                    }
                }
            } else if p == prev {
                if rem[p as usize] > 1u32 && nslot[p as usize] == 255u32 {
                    let mut sv = 255u32;
                    for sl in 0u32..5u32 {
                        if sv == 255u32 && ((free_mask >> sl) & 1u32) != 0u32 {
                            sv = sl;
                        }
                    }
                    if sv < 5u32 {
                        free_mask = free_mask ^ (1u32 << sv);
                        nslot[p as usize] = sv;
                        for i in 0u32..key_width {
                            cow[(sv * 128u32 + i) as usize] = col[i as usize];
                        }
                    }
                }
                rem[p as usize] -= 1u32;
            } else {
                if prev != 0xffff_ffffu32
                    && rem[prev as usize] > 0u32
                    && nslot[prev as usize] == 255u32
                {
                    let mut sv = 255u32;
                    for sl in 0u32..5u32 {
                        if sv == 255u32 && ((free_mask >> sl) & 1u32) != 0u32 {
                            sv = sl;
                        }
                    }
                    if sv < 5u32 {
                        free_mask = free_mask ^ (1u32 << sv);
                        nslot[prev as usize] = sv;
                        for i in 0u32..key_width {
                            cow[(sv * 128u32 + i) as usize] = col[i as usize];
                        }
                    }
                }
                let ld = nslot[p as usize];
                rem[p as usize] -= 1u32;
                if ld < 5u32 {
                    for i in 0u32..key_width {
                        col[i as usize] = cow[(ld * 128u32 + i) as usize];
                    }
                    if rem[p as usize] == 0u32 {
                        free_mask = free_mask | (1u32 << ld);
                        nslot[p as usize] = 255u32;
                    }
                } else {
                    let mut anc = [0u32; 64];
                    let mut n_anc = 0u32;
                    let mut cur = p;
                    let mut done = 0u32;
                    let mut bmode = 2u32;
                    let mut bsl = 255u32;
                    for _walk in 0u32..64u32 {
                        if done == 0u32 {
                            let cs = nslot[cur as usize];
                            if cs < 5u32 {
                                bmode = 3u32;
                                bsl = cs;
                                done = 1u32;
                            } else {
                                anc[n_anc as usize] = cur;
                                n_anc += 1u32;
                                let gp = parents[cur as u64];
                                if gp < cur {
                                    cur = gp;
                                } else {
                                    bmode = if positions[cur as u64] == 0u32 {
                                        1u32
                                    } else {
                                        2u32
                                    };
                                    done = 1u32;
                                }
                            }
                        }
                    }
                    if bmode == 1u32 {
                        for i in 0u32..key_width {
                            col[i as usize] = 0.0f32;
                        }
                    } else if bmode == 2u32 {
                        for i in 0u32..key_width {
                            col[i as usize] = state[base + i as u64 * width as u64];
                        }
                    } else {
                        for i in 0u32..key_width {
                            col[i as usize] = cow[(bsl * 128u32 + i) as usize];
                        }
                    }
                    for st in 0u32..n_anc {
                        let ar = anc[(n_anc - 1u32 - st) as usize];
                        let arow = ar as u64 * heads as u64 + h as u64;
                        let ao = arow * width as u64 + j as u64;
                        let aat = (ar as u64 * kv_heads as u64 + kh as u64) * key_width as u64;
                        let ad = arow * decay_stride as u64;
                        let mut aseen = 0.0f32;
                        for i in 0u32..key_width {
                            col[i as usize] *= exp(decay[ad + i as u64 * decay_step as u64]);
                            aseen += col[i as usize] * k[aat + i as u64];
                        }
                        let achg = (v[ao] - aseen) * rate[arow];
                        for i in 0u32..key_width {
                            col[i as usize] += k[aat + i as u64] * achg;
                        }
                    }
                }
            }
            let row = r as u64 * heads as u64 + h as u64;
            let o = row * width as u64 + j as u64;
            let at = (r as u64 * kv_heads as u64 + kh as u64) * key_width as u64;
            let d_base = row * decay_stride as u64;
            let mut seen = 0.0f32;
            for i in 0u32..key_width {
                col[i as usize] *= exp(decay[d_base + i as u64 * decay_step as u64]);
                seen += col[i as usize] * k[at + i as u64];
            }
            let change = (v[o] - seen) * rate[row];
            let mut read = 0.0f32;
            for i in 0u32..key_width {
                col[i as usize] += k[at + i as u64] * change;
                read += col[i as usize] * (q[at + i as u64] * scale);
            }
            out[o] = read;
            prev = r;
            loaded = 1u32;
        }
    }
    if store != 0u32 && loaded != 0u32 {
        for i in 0u32..key_width {
            keep[base + i as u64 * width as u64] = col[i as usize];
        }
    }
}

/// CPU tree-topology depthwise causal convolution kernel.
#[kernel]
fn cpu_tree_conv_body(
    x: Buf<F32>,
    w: Buf<F32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    parents: Buf<U32>,
    state: Buf<F32>,
    mut out: BufMut<F32>,
    mut keep: BufMut<F32>,
    jobs: u32,
    rows: u32,
    max_rows: u32,
    store: u32,
    #[build] width: u32,
    #[build] taps: u32,
) {
    if gid() >= jobs {
        return;
    }
    let c = gid() % width;
    let s = gid() / width;
    let hist = taps - 1u32;
    let st_base = s as u64 * hist as u64 * width as u64 + c as u64;
    let w_base = c as u64 * taps as u64;
    let seqs = jobs / width;
    let cap = if rows < max_rows { rows } else { max_rows };
    let lim = if cap < 64u32 { cap } else { 64u32 };
    let mut act_lo = 0u32;
    let mut act_hi = 0u32;
    for r in 0u32..lim {
        if slots[r as u64] == s {
            let p = parents[r as u64];
            let mut ok = 0u32;
            if p == 0xffff_ffffu32 {
                ok = 1u32;
            } else if p < r {
                let pa = if p < 32u32 {
                    (act_lo >> p) & 1u32
                } else {
                    (act_hi >> (p - 32u32)) & 1u32
                };
                if pa != 0u32 {
                    ok = 1u32;
                }
            }
            if ok != 0u32 {
                if r < 32u32 {
                    act_lo = act_lo | (1u32 << r);
                } else {
                    act_hi = act_hi | (1u32 << (r - 32u32));
                }
            }
        }
    }
    let mut hbuf = [0.0f32; 8];
    let mut last_r = 0xffff_ffffu32;
    for r in 0u32..lim {
        let r_slot = slots[r as u64];
        let r_act = if r < 32u32 {
            (act_lo >> r) & 1u32
        } else {
            (act_hi >> (r - 32u32)) & 1u32
        };
        if r_slot != s {
            if s == 0u32 && r_slot >= seqs {
                out[r as u64 * width as u64 + c as u64] = 0.0f32;
            }
        } else if r_act == 0u32 {
            out[r as u64 * width as u64 + c as u64] = 0.0f32;
        } else {
            let mut cur = r;
            let mut in_tree = 1u32;
            let mut root_pos = 0u32;
            let mut live_off = 0u32;
            for lag in 1u32..taps {
                let mut val = 0.0f32;
                if in_tree != 0u32 {
                    let p = parents[cur as u64];
                    if p < cur {
                        cur = p;
                        val = x[cur as u64 * width as u64 + c as u64];
                    } else {
                        in_tree = 0u32;
                        root_pos = positions[cur as u64];
                    }
                }
                if in_tree == 0u32 {
                    live_off += 1u32;
                    if root_pos != 0u32 {
                        val = state[st_base + (hist - live_off) as u64 * width as u64];
                    }
                }
                hbuf[(hist - lag) as usize] = val;
            }
            let mut sum = x[r as u64 * width as u64 + c as u64] * w[w_base + hist as u64];
            for j in 0u32..hist {
                sum += hbuf[j as usize] * w[w_base + j as u64];
            }
            out[r as u64 * width as u64 + c as u64] = sum;
            last_r = r;
        }
    }
    if store != 0u32 && last_r != 0xffff_ffffu32 {
        hbuf[(hist - 1u32) as usize] = x[last_r as u64 * width as u64 + c as u64];
        let mut cur = last_r;
        let mut in_tree = 1u32;
        let mut root_pos = 0u32;
        let mut live_off = 0u32;
        for lag in 1u32..hist {
            let mut val = 0.0f32;
            if in_tree != 0u32 {
                let p = parents[cur as u64];
                if p < cur {
                    cur = p;
                    val = x[cur as u64 * width as u64 + c as u64];
                } else {
                    in_tree = 0u32;
                    root_pos = positions[cur as u64];
                }
            }
            if in_tree == 0u32 {
                live_off += 1u32;
                if root_pos != 0u32 {
                    val = state[st_base + (hist - live_off) as u64 * width as u64];
                }
            }
            hbuf[(hist - 1u32 - lag) as usize] = val;
        }
        for k_idx in 0u32..hist {
            keep[st_base + k_idx as u64 * width as u64] = hbuf[k_idx as usize];
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = vec![self.seqs, self.rows.most(), self.heads, self.width],
    work = self.out() * self.key_width * 4,
    guess = GUESS,
    runs_on = self.zone,
    source = source(self.name(), self.body()),
    launches = kda_launches,
    commit = kda_commit,
    no_spare,
)]
struct CpuTreeKda {
    zone: ZoneKind,
    scale: f32,
    seqs: usize,
    rows: Extent,
    heads: usize,
    kv_heads: usize,
    key_width: usize,
    width: usize,
    vector_decay: bool,
    keeping: Keeping,
}

impl CpuTreeKda {
    fn name(&self) -> &'static str {
        if self.zone == ZoneKind::Cpu {
            "cpu_tree_kda_rows"
        } else {
            "tree_kda_rows"
        }
    }

    fn out(&self) -> usize {
        self.rows.most() * self.heads * self.width
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        let (ds, st) = if self.vector_decay {
            (self.key_width as u32, 1u32)
        } else {
            (1u32, 0u32)
        };
        cpu_tree_kda_body_ir(
            self.width as u32,
            self.key_width as u32,
            self.kv_heads as u32,
            self.heads as u32,
            st,
            ds,
        )
    }
}

fn kda_commit(k: &CpuTreeKda) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CpuTreeKda { keeping, ..*k })
}

fn kda_launches(k: &CpuTreeKda, step: &Step) -> Vec<Launch> {
    let jobs = k.seqs * k.heads * k.width;
    let mut args = vec![step.out(), k.keeping.keep(step), step.read(8)];
    args.extend((0..8).map(|i| step.read(i)));
    args.extend([
        Arg::count(usize::from(k.keeping != Keeping::Peeks)),
        Arg::size(k.keeping.rows(k.rows)),
        Arg::size(k.rows),
        Arg::count(jobs),
        Arg::value(&k.scale),
    ]);
    let shape = if k.zone == ZoneKind::Cpu {
        small(jobs)
    } else {
        Shape::Line(jobs)
    };
    vec![Launch { args, shape }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = vec![self.seqs, self.rows.most(), self.width, self.taps],
    work = self.rows.most() * self.width * self.taps * 2,
    guess = GUESS,
    runs_on = self.zone,
    source = source(self.name(), cpu_tree_conv_body_ir(self.width as u32, self.taps as u32)),
    launches = conv_launches,
    commit = conv_commit,
    no_spare,
)]
struct CpuTreeConv {
    zone: ZoneKind,
    seqs: usize,
    rows: Extent,
    width: usize,
    taps: usize,
    keeping: Keeping,
}

impl CpuTreeConv {
    fn name(&self) -> &'static str {
        if self.zone == ZoneKind::Cpu {
            "cpu_tree_conv_rows"
        } else {
            "tree_conv_rows"
        }
    }
}

fn conv_commit(k: &CpuTreeConv) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CpuTreeConv { keeping, ..*k })
}

fn conv_launches(k: &CpuTreeConv, step: &Step) -> Vec<Launch> {
    let jobs = k.seqs * k.width;
    let mut args: Vec<Arg> = (0..6).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        k.keeping.keep(step),
        Arg::count(jobs),
        Arg::size(k.keeping.rows(k.rows)),
        Arg::size(k.rows),
        Arg::count(usize::from(k.keeping != Keeping::Peeks)),
    ]);
    let shape = if k.zone == ZoneKind::Cpu {
        small(jobs)
    } else {
        Shape::Line(jobs)
    };
    vec![Launch { args, shape }]
}

fn propose_kda(zone: ZoneKind, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let sp = match_kda(tree, at, true)?;
    let kernel = CpuTreeKda {
        zone,
        scale: sp.scale,
        seqs: sp.seqs,
        rows: sp.rows,
        heads: sp.heads,
        kv_heads: sp.kv_heads,
        key_width: sp.key_width,
        width: sp.width,
        vector_decay: sp.vector_decay,
        keeping: sp.keeping,
    };
    Some(vec![Draft::new(kernel, sp.reads, kernel.out())])
}

fn propose_conv(zone: ZoneKind, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let sp = match_conv(tree, at, true)?;
    let kernel = CpuTreeConv {
        zone,
        seqs: sp.seqs,
        rows: sp.rows,
        width: sp.width,
        taps: sp.taps,
        keeping: sp.keeping,
    };
    Some(vec![Draft::new(
        kernel,
        sp.reads,
        sp.rows.most() * sp.width,
    )])
}

macro_rules! register_pair {
    ($cpu:literal, $gpu:literal, $f:ident, $cpu_fn:ident, $gpu_fn:ident) => {
        fn $cpu_fn(tree: &Tree, at: T) -> Option<Vec<Draft>> {
            $f(ZoneKind::Cpu, tree, at)
        }
        fn $gpu_fn(tree: &Tree, at: T) -> Option<Vec<Draft>> {
            $f(ZoneKind::Gpu, tree, at)
        }
        tessera_lower::rule!($cpu, $cpu_fn);
        tessera_lower::rule!($gpu, $gpu_fn);
    };
}

register_pair!(
    "cpu_tree_kda_rows",
    "tree_kda_rows",
    propose_kda,
    on_kda,
    on_kda_gpu
);
register_pair!(
    "cpu_tree_conv_rows",
    "tree_conv_rows",
    propose_conv,
    on_conv,
    on_conv_gpu
);
