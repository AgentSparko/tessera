//! Fused CUDA iHC pre-mix/head-mix and RMSNorm lowering rule.

use crate::kit::{flag_bf16, flag_bytes, form_bf16, kernel_file, plan_target, with_cuda_define};
use crate::mhc::bf16_mask;
use tessera_device::{Backend, needs};
use tessera_fused::{match_hc_head, match_hc_pre};
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const THREADS: usize = 256;

fn smem_bytes(count: usize) -> usize {
    (THREADS / 32 + count) * 4
}

tessera_lower::knob_table! {
    kernel "hc_pre_norm" as PreNormTune;
    max_slots = 4, knob 1..=4;
    stream = 0, knob 0..=1;
}

kernel_file! {
    kernel = "hc_pre",
    file = "hc_pre.cu",
    rule = "cuda_hc_pre_norm",
    check = check_pre_norm,
    concrete {
        threads: HC_PRE_THREADS = 256;
        min_blocks: HC_PRE_MIN_BLOCKS = 4, knob 1..=4;
    }
}

/// Fused CUDA iHC pre-mix or head-mix with RMSNorm.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.has_post { "cuda_hc_pre_norm" } else { "cuda_hc_head_norm" },
    sizes = [self.outer.most(), self.count, self.dim],
    work = self.outer.most() * (self.count + 1) * self.dim,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = pre_accepts,
    emits = pre_emits,
    emits_at = pre_emits_at,
    needs = needs(Backend::Cuda, smem_bytes(self.count), THREADS),
    source = pre_source(self),
    launches = pre_launches,
    load = pre_load,
    load_key = load_key((self.outer.most(), self.count, self.dim, self.has_post, self.flags, self.slots, self.stream, self.tune)),
    pdl,
)]
struct HcPreNorm {
    outer: Extent,
    count: usize,
    dim: usize,
    has_post: bool,
    pre_eps: f32,
    post_mag: f32,
    post_eps: f32,
    norm_eps: f32,
    /// Bitmask: bit0=hyper, 1=mixes, 2=scale, 3=base, 4=gain, 5=out, 6=post.
    flags: u8,
    slots: usize,
    stream: bool,
    tune: base::Tune,
}

fn pre_source(k: &HcPreNorm) -> Source {
    let entry = if k.has_post {
        "tessera_hc_pre_norm"
    } else {
        "tessera_hc_head_norm"
    };
    let mut src = PORT.source(k.tune, entry);
    src = with_cuda_define(src, "HC_PRE_COUNT", k.count);
    src = with_cuda_define(src, "HC_PRE_SLOTS", k.slots);
    if k.stream {
        src = with_cuda_define(src, "HC_PRE_STREAM", 1);
    }
    src
}

fn pre_accepts(k: &HcPreNorm, input: usize, form: &dyn Stored) -> bool {
    input < 5 && form_bf16(form) == Some(flag_bf16(k.flags, input as u8))
}

fn pre_emits(k: &HcPreNorm, form: &dyn Stored) -> bool {
    pre_emits_at(k, 0, form)
}

fn pre_emits_at(k: &HcPreNorm, output: usize, form: &dyn Stored) -> bool {
    let n = if k.has_post { 2 } else { 1 };
    output < n && form_bf16(form) == Some(flag_bf16(k.flags, 5 + output as u8))
}

fn pre_load(k: &HcPreNorm, _: usize) -> Option<Load> {
    let r = k.outer.most().max(1);
    let m = k.flags;
    let d4 = k.dim / 4;
    let cached = d4 <= k.slots * THREADS;
    let trips = d4.div_ceil(THREADS) as f64 * if cached { 1.0 } else { 2.0 };
    let rd_h = flag_bytes(m, 0, r * k.count * k.dim) * if cached { 1.0 } else { 2.0 };
    let rd_g = flag_bytes(m, 4, k.dim);
    let wr_o = flag_bytes(m, 5, r * k.dim);
    let wr_p = if k.has_post {
        flag_bytes(m, 6, r * k.count)
    } else {
        0.0
    };
    let trip = Ops {
        loads: (k.count + 1) as f64,
        stores: 1.0,
        float: (k.count * 8 + 16) as f64,
        width: if flag_bf16(m, 0) { 8.0 } else { 16.0 },
        fresh: 1.0,
        ..Ops::default()
    };
    Some(Load {
        threads: r * THREADS,
        group: THREADS,
        trips,
        trip,
        reads: vec![rd_h, rd_g],
        written: wr_o + wr_p,
        flight: 64.0,
        group_bytes: smem_bytes(k.count) as f64,
    })
}

fn pre_launches(k: &HcPreNorm, step: &Step) -> Vec<Launch> {
    let (c, v) = (Arg::count, Arg::value::<f32>);
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.out(),
    ];
    if k.has_post {
        args.push(step.out_at(1));
        args.extend([
            Arg::size(k.outer),
            c(k.dim),
            v(&k.pre_eps),
            v(&k.post_mag),
            v(&k.post_eps),
            v(&k.norm_eps),
            c(usize::from(k.flags)),
        ]);
    } else {
        args.extend([
            Arg::size(k.outer),
            c(k.dim),
            v(&k.pre_eps),
            v(&k.norm_eps),
            c(usize::from(k.flags)),
        ]);
    }
    vec![Launch {
        args,
        shape: Shape::grid((k.outer.most().max(1), 1), THREADS),
    }]
}

fn strip_broadcast(tree: &Tree, mut t: T) -> T {
    while !tree.root(t)
        && matches!(
            tree.node(t).term,
            Term::Op(Op::View(View::Reshape(_) | View::Expand { .. }))
        )
    {
        t = tree.node(t).args[0];
    }
    t
}

fn check_pre_norm(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    let end = tree.node(at);
    let Term::Stage(Stage::RmsNorm { eps: norm_eps }) = end.term else {
        return None;
    };
    let mix_t = end.args[0];
    if tree.root(mix_t) {
        return None;
    }
    let mix = tree.node(mix_t);
    let Term::Op(Op::Mix(axis)) = mix.term else {
        return None;
    };
    let (hyper, pre_w) = (mix.args[0], *mix.args.get(1)?);
    let axis = axis as usize;
    let x = tree.node(hyper);
    if x.shape.len() != axis + 2 {
        return None;
    }
    let Extent::Fixed(count) = *x.extents.get(axis)? else {
        return None;
    };
    if x.extents[axis + 1].runtime() {
        return None;
    }
    let rows_prod: usize = x.shape[..axis].iter().product();
    let outer = match &x.extents[..axis] {
        [one] => *one,
        exts if exts.iter().any(Extent::runtime) => return None,
        _ => Extent::Fixed(rows_prod),
    };
    let rows = outer.most();
    let dim = x.shape[axis + 1];
    if rows == 0
        || count == 0
        || dim == 0
        || !dim.is_multiple_of(4)
        || u32::try_from(rows).is_err()
        || u32::try_from(count).is_err()
        || u32::try_from(dim).is_err()
    {
        return None;
    }
    let gain = strip_broadcast(tree, end.args[1]);
    if tree.node(gain).shape.as_slice() != [dim] {
        return None;
    }
    let (h_b, g_b, o_b) = (
        form_bf16(x.form)?,
        form_bf16(tree.node(gain).form)?,
        form_bf16(writable(end.form))?,
    );
    let tgt = plan_target(tree, rows);
    let pt = PreNormTune::at(&tree.knobs, tgt);
    let slots = (dim / 4).div_ceil(THREADS).clamp(1, pt.max_slots());
    let stream = pt.stream() != 0;
    let tune = port.tune(&tree.knobs, &tgt);

    let (mixes, scale, base, pre_eps, post) =
        if let Some(m) = match_hc_pre(tree, mix_t, pre_w, axis, rows, count) {
            let leaked = (m.post.0 + 1..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&m.post));
            if leaked || m.post == at {
                return None;
            }
            (
                m.mixes,
                m.scale,
                m.base,
                m.pre_eps,
                Some((m.post, m.post_mag, m.post_eps)),
            )
        } else {
            let m = match_hc_head(tree, pre_w, rows, count)?;
            (m.mixes, m.scale, m.base, m.pre_eps, None)
        };

    let post_b = match post {
        Some((p, _, _)) => form_bf16(writable(tree.node(p).form))?,
        None => false,
    };
    let flags = bf16_mask(&[
        h_b,
        form_bf16(tree.node(mixes).form)?,
        form_bf16(tree.node(scale).form)?,
        form_bf16(tree.node(base).form)?,
        g_b,
        o_b,
        post_b,
    ]);
    let (has_post, post_mag, post_eps) = match post {
        Some((_, mag, eps)) => (true, mag, eps),
        None => (false, 0.0, 0.0),
    };
    let kernel = HcPreNorm {
        outer,
        count,
        dim,
        has_post,
        pre_eps,
        post_mag,
        post_eps,
        norm_eps,
        flags,
        slots,
        stream,
        tune,
    };
    let mut draft = Draft::new(kernel, [hyper, mixes, scale, base, gain], rows * dim);
    if let Some((p, _, _)) = post {
        draft = draft.also(p, rows * count);
    }
    Some(Ok(vec![draft]))
}
