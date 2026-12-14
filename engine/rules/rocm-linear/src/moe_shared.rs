//! Fused ROCm picked trellis Mix with BF16 shared-expert down projection.

use crate::moe::{
    DECODE_SMEM, MixMatch, match_mix_site, mix_source, shared_tune, tile_key, tile_shape,
};
use crate::plan_target;
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_linear::io::{BLOCK, THREADS, rocm_needs};
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Step, T, Term, Tree};

/// Fused picked trellis decode, weighted Mix, and BF16 shared down.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed("rocm_picked_mix_shared"),
    sizes = [self.site.rows, self.site.n, self.site.k, self.k_top, self.k_sh],
    work = self.site.rows * self.site.n * self.site.k + (self.site.rows / self.k_top) * self.site.n * self.k_sh,
    accepts = mix_sh_accepts,
    emits = self.site.emits(form),
    needs = rocm_needs(DECODE_SMEM, THREADS, false),
    order = Order::PerConfig,
    source = mix_source(self.min_blocks, self.book, true),
    launches = mix_sh_launches,
    load = mix_sh_load,
    load_key = tessera_lower::load_key((
        tile_key(&self.site, 0, 1),
        self.k_top,
        self.book,
        self.k_sh,
        self.sh_splits,
        self.gate_mode,
    )),
    unproven,
)]
struct RocmPickedMixShared {
    site: tessera_lower::sites::Coded,
    bits: u32,
    book: u32,
    k_top: usize,
    k_sh: usize,
    sh_splits: usize,
    gate_mode: u32,
    min_blocks: Option<usize>,
}

fn mix_sh_accepts(k: &RocmPickedMixShared, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => k.site.accepts(input, form),
        7 => form.name() == BF16_FORM.name(),
        _ => form.name() == "f32",
    }
}

fn mix_sh_load(k: &RocmPickedMixShared, _: usize) -> Option<Load> {
    let toks = k.site.rows / k.k_top;
    let mut load = k.site.load(BLOCK, THREADS);
    load.group_bytes = DECODE_SMEM as f64;
    load.threads = (k.site.n / BLOCK) * toks * (k.k_top + k.sh_splits) * THREADS;
    load.reads.push((4 * k.site.rows) as f64);
    load.reads.push((4 * toks * k.k_sh) as f64);
    load.reads.push((2 * k.site.n * k.k_sh) as f64);
    if k.gate_mode != 0 {
        load.reads.push((4 * toks) as f64);
    }
    load.written = (4 * toks * k.site.n) as f64;
    Some(load)
}

fn mix_sh_launches(k: &RocmPickedMixShared, step: &Step) -> Vec<Launch> {
    let s = k.site;
    let toks = s.rows / k.k_top;
    let has_gate = k.gate_mode != 0;
    let gate_arg = step.read(if has_gate { 8 } else { 0 });
    let extra_idx = 8 + usize::from(has_gate);
    let extra_arg = step.read(if s.post == 1 { extra_idx } else { 0 });
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        s.su_arg(step, 3),
        s.sv_arg(step, 4),
        step.read(5),
        extra_arg,
        step.read(6),
        step.read(7),
        gate_arg,
        step.out(),
        step.out_at(1),
        step.out_at(2),
        Arg::count(s.rows),
        Arg::count(s.n),
        Arg::count(s.k),
        Arg::count(s.count),
        Arg::count(s.repeat),
        Arg::count(s.first),
        Arg::value(&k.bits),
        Arg::count(k.k_top),
        Arg::value(&s.post),
        Arg::count(k.k_sh),
        Arg::count(k.sh_splits),
        Arg::value(&k.gate_mode),
    ];
    vec![Launch {
        args,
        shape: tile_shape(&s, toks * (k.k_top + k.sh_splits), 1),
    }]
}

fn peel_reshape(tree: &Tree, mut t: T) -> T {
    while !tree.root(t) {
        let n = tree.node(t);
        if matches!(n.term, Term::Op(Op::View(View::Reshape(_)))) && n.args.len() == 1 {
            t = n.args[0];
        } else {
            break;
        }
    }
    t
}

fn match_bf16_mm(tree: &Tree, mm_t: T, toks: usize, out_dim: usize) -> Option<(T, T, usize)> {
    let mn = tree.node(mm_t);
    if mn.term != Term::Op(Op::Matmul) || mn.form.name() != "f32" {
        return None;
    }
    let &[x_sh, w_sh] = mn.args.as_slice() else {
        return None;
    };
    if tree.node(x_sh).form.name() != "f32"
        || !tree.leaf(w_sh)
        || tree.node(w_sh).form.name() != BF16_FORM.name()
    {
        return None;
    }
    let &[wn, k_sh] = tree.node(w_sh).shape.as_slice() else {
        return None;
    };
    if wn != out_dim
        || k_sh == 0
        || tree.elements(x_sh) != toks * k_sh
        || tree.elements(mm_t) != toks * out_dim
    {
        return None;
    }
    Some((x_sh, w_sh, k_sh))
}

fn match_shared_arm(
    tree: &Tree,
    sh_t: T,
    toks: usize,
    out_dim: usize,
    shape: &[usize],
) -> Option<(T, T, usize, Option<T>, u32)> {
    let sn = tree.node(sh_t);
    if sn.term == Term::Stage(Stage::Mul) && sn.args.len() == 2 && sn.shape == shape {
        let last = (shape.len() - 1) as u32;
        let [ma, mb] = [sn.args[0], sn.args[1]];
        for (mm_t, exp_t) in [(ma, mb), (mb, ma)] {
            if tree.root(mm_t) || tree.root(exp_t) {
                continue;
            }
            let en = tree.node(exp_t);
            let Term::Op(Op::View(View::Expand { axis, .. })) = en.term else {
                continue;
            };
            if axis != last || en.shape != shape || en.args.len() != 1 {
                continue;
            }
            let src = en.args[0];
            let src_n = tree.node(src);
            if src_n.shape.len() != shape.len()
                || src_n.shape[last as usize] != 1
                || src_n.shape[..last as usize] != shape[..last as usize]
                || tree.elements(src) != toks
            {
                continue;
            }
            let (gate_t, gate_mode) = if !tree.root(src)
                && src_n.term == Term::Stage(Stage::Act(Act::Sigmoid))
                && src_n.args.len() == 1
            {
                (peel_reshape(tree, src_n.args[0]), 2u32)
            } else {
                (peel_reshape(tree, src), 1u32)
            };
            if tree.node(gate_t).form.name() != "f32" || tree.elements(gate_t) != toks {
                continue;
            }
            if let Some((x_sh, w_sh, k_sh)) = match_bf16_mm(tree, mm_t, toks, out_dim) {
                return Some((x_sh, w_sh, k_sh, Some(gate_t), gate_mode));
            }
        }
        return None;
    }
    let (x_sh, w_sh, k_sh) = match_bf16_mm(tree, sh_t, toks, out_dim)?;
    Some((x_sh, w_sh, k_sh, None, 0))
}

/// Matches rotated picked trellis Mix added to BF16 shared down.
pub(crate) fn propose_mix_shared(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add)
        || node.form.name() != "f32"
        || node.args.len() != 2
        || node.shape.is_empty()
    {
        return None;
    }
    let [a, b] = [node.args[0], node.args[1]];
    for (routed_t, sh_t) in [(a, b), (b, a)] {
        if tree.root(routed_t) || tree.root(sh_t) {
            continue;
        }
        let Some(MixMatch {
            site,
            reads,
            w_t,
            bits,
            book,
            k_top,
            toks,
        }) = match_mix_site(tree, routed_t)
        else {
            continue;
        };
        if tree.elements(at) != toks * site.n {
            continue;
        }
        let Some((x_sh, w_sh, k_sh, gate_t, gate_mode)) =
            match_shared_arm(tree, sh_t, toks, site.n, &node.shape)
        else {
            continue;
        };
        let target = plan_target(tree, site.rows);
        let (sh_splits, min_blocks) = shared_tune(&tree.knobs, target);
        let kernel = RocmPickedMixShared {
            site,
            bits,
            book,
            k_top,
            k_sh,
            sh_splits,
            gate_mode,
            min_blocks,
        };
        let mut mix_reads = vec![
            reads[0], reads[1], reads[2], reads[3], reads[4], w_t, x_sh, w_sh,
        ];
        if let Some(g) = gate_t {
            mix_reads.push(g);
        }
        if site.post == 1 {
            mix_reads.push(reads[5]);
        }
        let draft = Draft::new(kernel, mix_reads, toks * site.n)
            .scratch(toks * (k_top + 1) * site.n)
            .counters(toks * (site.n / BLOCK));
        return Some(vec![draft]);
    }
    None
}
