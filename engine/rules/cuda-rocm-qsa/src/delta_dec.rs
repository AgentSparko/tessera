//! Coalesced CUDA Gated DeltaNet decode rule.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, ByBackend, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Read,
    Shape, Source, Step, T, Tree, load_key, plan_target, sites,
};

const DEC_MAX_ROWS: usize = 32;
const CFG: [(usize, usize, usize, usize); 2] = [(64, 16, 1_280, 640), (256, 32, 3_072, 1_536)];

tessera_lower::knob_table! {
    kernel "cuda_delta_dec_fast";
    dec_max_rows = DEC_MAX_ROWS, knob 0..=u32::MAX as u64;
    dec_max_rows = 63, chip "sm_121";
    wide_min_rows = 2, knob 1..=33;
    wide_min_rows = 1, chip "sm_121";
    groups = 8, knob 1..=24;
    v4_warps = 8, knob 2..=8;
    v4_warps = 4, chip "sm_120";
    v4_warps = 2, chip "sm_121";
    v4_groups = 3, knob 1..=12;
    v4_groups = 2, chip "sm_120";
    v4_groups = 4, chip "sm_121";
    v4_groups = 8, rows 25..=63, chip "sm_121";
    fast_exp = 0, knob 0..=1;
    fast_exp = 1, chip "sm_121";
    evict = 0, knob 0..=2;
    evict = 2, chip "sm_121";
    lds4 = 0, knob 0..=1;
    lds4 = 1, chip "sm_121";
}

fn dec_cfg(wide: bool, v4_warps: usize) -> (usize, usize, usize, usize) {
    if !wide {
        CFG[0]
    } else {
        (
            v4_warps * 32,
            32,
            1024 + 256 * v4_warps,
            512 + 128 * v4_warps,
        )
    }
}

tessera_device::device_module!(
    delta_dec_text = Cuda("delta_dec.cu", include_str!("delta_dec.cu"), &[])
);

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    let n = form.name();
    (n == BF16_FORM.name())
        .then_some(true)
        .or_else(|| (n == F32_FORM.name()).then_some(false))
}

fn dec_source(k: &CudaDeltaDecFast) -> Source {
    const NAMES: [&str; 16] = [
        "cuda_delta_dec128_fast",
        "cuda_delta_dec128_fast_bf16",
        "cuda_delta_dec128_v4",
        "cuda_delta_dec128_v4_bf16",
        "cuda_delta_dec128_fast_commit",
        "cuda_delta_dec128_fast_commit_bf16",
        "cuda_delta_dec128_v4_commit",
        "cuda_delta_dec128_v4_commit_bf16",
        "cuda_delta_dec128_fast_vd",
        "cuda_delta_dec128_fast_vd_bf16",
        "cuda_delta_dec128_v4_vd",
        "cuda_delta_dec128_v4_vd_bf16",
        "cuda_delta_dec128_fast_vd_commit",
        "cuda_delta_dec128_fast_vd_commit_bf16",
        "cuda_delta_dec128_v4_vd_commit",
        "cuda_delta_dec128_v4_vd_commit_bf16",
    ];
    let commit = k.keeping == Keeping::Commits;
    let has_bf16 = if commit {
        (k.flags & 0x1e) != 0
    } else {
        k.flags != 0
    };
    let idx = (usize::from(k.site.vector_decay) << 3)
        | (usize::from(commit) << 2)
        | (usize::from(k.wide) << 1)
        | usize::from(has_bf16);
    let mut defs = Vec::new();
    if k.wide {
        if k.v4_warps != 8 {
            defs.push(("DDEC_V4_WARPS", k.v4_warps));
        }
        if k.groups != 3 {
            defs.push(("DDEC_V4_GROUPS", k.groups));
        }
    } else if k.groups != 8 {
        defs.push(("DDEC_GROUPS", k.groups));
    }
    if k.fast_exp {
        defs.push(("DDEC_FAST_EXP", 1));
    }
    if k.evict > 0 {
        defs.push(("DDEC_EVICT", k.evict));
    }
    if k.lds4 {
        defs.push(("DDEC_LDS4", 1));
    }
    let all_bf16 = if commit {
        (k.flags & 0x1e) == 0x1e
    } else {
        (k.flags & 0x3f) == 0x3f
    };
    if all_bf16 {
        defs.push(("DDEC_ALL_BF16", 1));
    }
    let text = tessera_device::cuda_prefixed(delta_dec_text(), defs);
    Source::Fixed {
        text: ByBackend::from_fn(move |_| text),
        entry: NAMES[idx],
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_dec_fast",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS * 0.20,
    accepts = dec_accepts,
    emits = dec_emits,
    needs = dec_needs(self.wide, self.v4_warps, self.keeping == Keeping::Commits, self.site.vector_decay),
    order = Order::PerConfig,
    source = dec_source(self),
    launches = dec_launches,
    commit = dec_commit,
    load = dec_load,
    load_key = dec_load_key(self),
    no_spare,
    pdl,
)]
struct CudaDeltaDecFast {
    site: sites::Delta,
    keeping: Keeping,
    wide: bool,
    flags: u8,
    v4_warps: usize,
    groups: usize,
    fast_exp: bool,
    evict: usize,
    lds4: bool,
}

fn dec_needs(wide: bool, v4_warps: usize, commit: bool, vector_decay: bool) -> Needs {
    let (threads, _, smem, c_smem) = dec_cfg(wide, v4_warps);
    let base = if commit { c_smem } else { smem };
    let extra = if vector_decay { 512 } else { 0 };
    needs(Backend::Cuda, base + extra, threads)
}

fn dec_load_key(k: &CudaDeltaDecFast) -> u64 {
    let d = &k.site;
    load_key((
        (d.seqs, d.rows, d.heads, d.kv_heads, d.key_width, d.width),
        (
            d.vector_decay,
            k.keeping as u8,
            k.wide,
            k.flags,
            k.v4_warps,
            k.groups,
            k.fast_exp,
            k.evict,
            k.lds4,
        ),
    ))
}

fn dec_load(k: &CudaDeltaDecFast, _: usize) -> Option<Load> {
    if !k.site.vector_decay {
        return None;
    }
    let d = &k.site;
    let b = |i: u8| if (k.flags & (1u8 << i)) != 0 { 2 } else { 4 };
    let (commit, store) = (k.keeping == Keeping::Commits, k.keeping != Keeping::Peeks);
    let (threads, tile_w, _, _) = dec_cfg(k.wide, k.v4_warps);
    let active = d.seqs.min(d.rows.most().max(1));
    let v_tiles = (d.width / tile_w).max(1);
    let state_bytes = (active * d.heads * d.key_width * d.width * 4) as f64;
    let rows = d.rows.most().max(1) as f64;
    let decay_w = if d.vector_decay { d.key_width } else { 1 };
    let qkd_bytes = rows
        * (d.kv_heads * d.key_width * (if commit { 0 } else { b(0) } + b(1))
            + d.heads * decay_w * b(3)) as f64;
    let out_bytes = if commit {
        0.0
    } else {
        rows * (d.heads * d.width * b(5)) as f64
    };
    let vec = if k.wide { 4 } else { 2 };
    let warps = (threads / 32).max(1);
    let i_per = d.key_width.div_ceil(4 * warps);
    let trips = (rows / active.max(1) as f64).max(1.0);
    Some(Load {
        threads: active * d.heads * v_tiles * threads,
        group: threads,
        trips,
        trip: Ops {
            float: (i_per * vec * 4) as f64,
            special: (decay_w as f64) / (threads as f64),
            ..Ops::default()
        },
        reads: vec![state_bytes + rows * (d.heads * d.width * b(2)) as f64 + qkd_bytes],
        written: if store { state_bytes } else { 0.0 } + out_bytes,
        flight: if k.wide { 64.0 } else { 32.0 },
        ..Load::default()
    })
}

fn dec_accepts(k: &CudaDeltaDecFast, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => form_bf16(form) == Some((k.flags & (1u8 << input)) != 0),
        5 | 6 => !form.narrow(),
        7 => form.name() == F32_FORM.name(),
        _ => false,
    }
}

fn dec_emits(k: &CudaDeltaDecFast, form: &dyn Stored) -> bool {
    form_bf16(form) == Some((k.flags & (1u8 << 5)) != 0)
}

fn dec_launches(k: &CudaDeltaDecFast, step: &Step) -> Vec<Launch> {
    let (s, rows) = (&k.site, k.keeping.rows(k.site.rows));
    let sf = usize::from(k.keeping != Keeping::Peeks) | (usize::from(k.flags) << 8);
    let (threads, tile_w, _, _) = dec_cfg(k.wide, k.v4_warps);
    let across = s.seqs.min(rows.most()) * s.heads * (s.width / tile_w);
    let tail = [
        step.out(),
        k.keeping.keep(step),
        Arg::value(&s.scale),
        Arg::count(s.seqs),
        Arg::count(s.heads),
        Arg::count(s.kv_heads),
        Arg::count(s.width),
        Arg::size(rows),
        Arg::count(sf),
    ];
    let args = (0..8).map(|i| step.read(i)).chain(tail).collect();
    let shape = Shape::Grid {
        across,
        down: 1,
        threads,
    };
    vec![Launch { args, shape }]
}

fn dec_commit(k: &CudaDeltaDecFast) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaDeltaDecFast { keeping, ..*k })
}

fn propose_dec_fast(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let s: sites::Delta = tree.site(at)?;
    let ok = s.householder == 1
        && s.key_width == 128
        && s.width >= 16
        && s.width.is_multiple_of(16)
        && s.kv_heads > 0
        && s.heads > 0
        && s.heads.is_multiple_of(s.kv_heads)
        && s.seqs > 0
        && (s.seqs >= 5 || s.heads >= 8);
    let rows = s.rows.most();
    let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
    let wide = rows >= tune.wide_min_rows() && s.width.is_multiple_of(32);
    let blocks = s
        .seqs
        .min(rows)
        .checked_mul(s.heads)?
        .checked_mul(s.width / CFG[usize::from(wide)].1)?;
    let in_bounds = ok
        && rows > 0
        && rows <= u32::MAX as usize
        && blocks > 0
        && s.seqs <= i32::MAX as usize
        && s.heads.max(s.width) <= u32::MAX as usize;
    let dec_max = tune.dec_max_rows();
    if !in_bounds || rows > dec_max {
        return None;
    }
    let v4_warps = match tune.v4_warps() {
        2 | 3 => 2,
        4..=7 => 4,
        _ => 8,
    };
    let groups = if wide {
        tune.v4_groups()
    } else {
        tune.groups()
    };
    let (idx, [slots, positions]) = s.state?;
    let mut flags = u8::from(form_bf16(tree.node(at).form)?) << 5;
    for (i, r) in s.reads.into_iter().enumerate() {
        flags |= u8::from(form_bf16(tree.node(r).form)?) << i;
    }
    let mut reads: Vec<Read> = s.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let k = CudaDeltaDecFast {
        site: s,
        keeping: tree.keeping(),
        wide,
        flags,
        v4_warps,
        groups,
        fast_exp: tune.fast_exp() != 0,
        evict: tune.evict(),
        lds4: tune.lds4() != 0,
    };
    Some(vec![Draft::new(k, reads, s.out())])
}

cuda_rule!("cuda_delta_dec_fast", propose_dec_fast);
