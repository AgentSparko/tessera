//! Blocked CPU implicit-GEMM near conv and bias-fused 1x1 conv.

use tessera_codegen::form::Read;
use tessera_codegen::prelude::*;
use tessera_graph::{Act, Op, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Near;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Shape, Step, T, Term, Tree, ZoneKind, source,
};

/// Target task count per launch to keep cores balanced.
const TARGET_TASKS: usize = 64;

/// One thread per row strip by 32 output columns.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn cpu_near_tiled(
    x: Buf<F32>,
    ids: Buf<U32>,
    #[form(form)] w: Buf<Dyn>,
    bias: Buf<F32>,
    resid: Buf<F32>,
    mut out: BufMut<F32>,
    m: u32,
    n: u32,
    pixels: u32,
    in_pixels: u32,
    cin: u32,
    taps_flags: u32,
    strip: u32,
    #[build] form: &'static dyn Stored,
) {
    let blocks = (n + 31) / 32;
    let row0 = (gid() / blocks) * strip;
    let col = (gid() % blocks) * 32;
    if row0 >= m {
        return;
    }
    let rows = if m - row0 < strip { m - row0 } else { strip };
    let cols = if n - col < 32 { n - col } else { 32 };
    out.near_dots(
        (col << 6) | cols,
        n,
        x,
        ids,
        w,
        bias,
        resid,
        row0,
        rows,
        pixels,
        in_pixels,
        cin,
        taps_flags,
    );
}

fn plain_weight(form: &dyn Stored) -> bool {
    matches!(form.read(), Read::F32 | Read::Bf16 | Read::F16 | Read::Fp8)
}

/// Blocked CPU near or bias-fused 1x1 conv with L1 epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_near_tiled",
    sizes = [self.m, self.n, self.k()],
    work = self.m * self.n * self.k(),
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    accepts = near_accepts,
    source = source("cpu_near_tiled", cpu_near_tiled_ir(self.form)),
    launches = near_launches,
)]
struct CpuNear {
    m: usize,
    n: usize,
    pixels: usize,
    in_pixels: usize,
    cin: usize,
    taps: usize,
    flags: u32,
    form: &'static dyn Stored,
}

impl CpuNear {
    fn k(&self) -> usize {
        if self.taps > 0 {
            self.taps * self.cin
        } else {
            self.cin
        }
    }
}

fn near_accepts(k: &CpuNear, input: usize, form: &dyn Stored) -> bool {
    let w_at = 1 + usize::from(k.taps > 0);
    if input == w_at {
        form.name() == k.form.name()
    } else {
        !form.narrow()
    }
}

fn near_launches(k: &CpuNear, step: &Step) -> Vec<Launch> {
    let has_ids = k.taps > 0;
    let has_bias = (k.flags & 1) != 0;
    let has_add = (k.flags & 4) != 0;
    let w_at = 1 + usize::from(has_ids);
    let b_at = w_at + 1;
    let r_at = b_at + usize::from(has_bias);
    let pick = |ok, idx| step.read(if ok { idx } else { 0 });
    let blocks = k.n.div_ceil(32);
    let max_stripes = k.m.div_ceil(64).max(1);
    let stripes = TARGET_TASKS.div_ceil(blocks).clamp(1, max_stripes);
    let strip = k.m.div_ceil(stripes);
    let taps_flags = ((k.taps as u32) << 5) | (k.flags & 31);
    let args = vec![
        step.read(0),
        pick(has_ids, 1),
        step.read(w_at),
        pick(has_bias, b_at),
        pick(has_add, r_at),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.pixels),
        Arg::count(k.in_pixels),
        Arg::count(k.cin),
        Arg::value(&taps_flags),
        Arg::count(strip),
    ];
    let shape = Shape::Grid {
        across: stripes * blocks,
        down: 1,
        threads: 1,
    };
    vec![Launch { args, shape }]
}

struct ConvBase {
    src: T,
    ids: Option<T>,
    w: T,
    m: usize,
    n: usize,
    pixels: usize,
    in_pixels: usize,
    cin: usize,
    taps: usize,
    form: &'static dyn Stored,
}

fn match_base(tree: &Tree, mat: T) -> Option<ConvBase> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) || node.form.name() != "f32" {
        return None;
    }
    let [x, w] = node.args[..] else {
        return None;
    };
    let wn = tree.node(w);
    let [n, k] = wn.shape[..] else {
        return None;
    };
    if n == 0 || k == 0 || !tree.leaf(w) || !plain_weight(wn.form) {
        return None;
    }
    let elems = tree.elements(x);
    if !elems.is_multiple_of(k) {
        return None;
    }
    let m = elems / k;
    if m == 0 || tree.elements(mat) != m.checked_mul(n)? {
        return None;
    }
    if let Some(near) = tree.site::<Near>(x) {
        if near.pixels == 0
            || k != near.taps * near.cin
            || tree.node(near.src).form.name() != "f32"
            || u32::try_from(near.pixels).is_err()
            || u32::try_from(near.in_pixels).is_err()
            || u32::try_from(near.cin).is_err()
            || near.taps > (u32::MAX as usize >> 5)
        {
            return None;
        }
        return Some(ConvBase {
            src: near.src,
            ids: Some(near.ids),
            w,
            m,
            n,
            pixels: near.pixels,
            in_pixels: near.in_pixels,
            cin: near.cin,
            taps: near.taps,
            form: wn.form,
        });
    }
    if tree.node(x).form.name() != "f32" || u32::try_from(k).is_err() {
        return None;
    }
    Some(ConvBase {
        src: x,
        ids: None,
        w,
        m,
        n,
        pixels: 0,
        in_pixels: 0,
        cin: k,
        taps: 0,
        form: wn.form,
    })
}

fn is_bias(tree: &Tree, t: T, n: usize) -> bool {
    let bn = tree.node(t);
    bn.form.name() == "f32" && tree.elements(t) == n && bn.shape.last() == Some(&n)
}

fn is_resid(tree: &Tree, t: T, shape: &[usize], m: usize, n: usize) -> bool {
    let rn = tree.node(t);
    rn.form.name() == "f32" && tree.elements(t) == m * n && rn.shape == shape
}

fn match_bias(tree: &Tree, at: T) -> Option<(ConvBase, Option<T>)> {
    if let Some(b) = match_base(tree, at) {
        return Some((b, None));
    }
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) || node.form.name() != "f32" {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    for (mat, rhs) in [(a, b), (b, a)] {
        if mat == rhs || tree.root(mat) {
            continue;
        }
        if let Some(base) = match_base(tree, mat)
            && is_bias(tree, rhs, base.n)
        {
            return Some((base, Some(rhs)));
        }
    }
    None
}

fn match_act(tree: &Tree, at: T) -> Option<(ConvBase, Option<T>, u32)> {
    let node = tree.node(at);
    if node.form.name() == "f32" {
        let act_bit = match node.term {
            Term::Stage(Stage::Act(Act::Silu)) => 2u32,
            Term::Stage(Stage::Act(Act::Sigmoid)) => 16u32,
            _ => 0u32,
        };
        if act_bit != 0 {
            let arg = *node.args.first()?;
            if !tree.root(arg)
                && let Some((base, bias)) = match_bias(tree, arg)
            {
                return Some((base, bias, act_bit));
            }
        }
    }
    let (base, bias) = match_bias(tree, at)?;
    Some((base, bias, 0))
}

fn match_conv(tree: &Tree, at: T) -> Option<(ConvBase, Option<T>, Option<T>, u32)> {
    let node = tree.node(at);
    if node.form.name() != "f32" {
        return None;
    }
    if node.term == Term::Stage(Stage::Add)
        && let [a, b] = node.args[..]
    {
        for (inner, resid) in [(a, b), (b, a)] {
            if inner == resid || tree.root(inner) {
                continue;
            }
            if let Some((base, bias, act_bit)) = match_act(tree, inner)
                && is_resid(tree, resid, &node.shape, base.m, base.n)
            {
                let mut flags = 4u32 | act_bit;
                if bias.is_some() {
                    flags |= 1;
                }
                if act_bit != 0 {
                    flags |= 8;
                }
                return Some((base, bias, Some(resid), flags));
            }
        }
    }
    let (base, bias, act_bit) = match_act(tree, at)?;
    let flags = u32::from(bias.is_some()) | act_bit;
    Some((base, bias, None, flags))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (base, bias, resid, flags) = match_conv(tree, at)?;
    // Leave plain dense matmuls without 1D bias to cpu_tiled.
    if base.ids.is_none() && bias.is_none() {
        return None;
    }
    if u32::try_from(base.m).is_err() || base.n > (u32::MAX as usize >> 6) {
        return None;
    }
    let k = CpuNear {
        m: base.m,
        n: base.n,
        pixels: base.pixels,
        in_pixels: base.in_pixels,
        cin: base.cin,
        taps: base.taps,
        flags,
        form: base.form,
    };
    let reads = [Some(base.src), base.ids, Some(base.w), bias, resid]
        .into_iter()
        .flatten();
    Some(vec![Draft::new(k, reads, base.m * base.n)])
}

tessera_lower::rule!("cpu_near_tiled", propose);
