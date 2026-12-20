//! Blackwell fused M=5..16 MXFP8 SwiGLU verify matmul kernel.

use super::{
    BN, MAX_M, MIN_M, THREADS, VerifyTune, check_bounds, has_blocking_knobs, is_mx8_form,
    one_chunk, pick_ks, plain_bf16, smem_bytes,
};
use crate::kit::plan_target;
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_linear::io::x_accepts;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

pub const SRC: &str = include_str!("swiglu.cu");
const VERIFY_INC: &[(&str, &str)] = &[("verify.cu", super::SRC)];

tessera_device::device_module!(
    swiglu_source,
    swiglu_source_with = Cuda("mxfp8_verify_swiglu.kernel", SRC, VERIFY_INC)
);

/// Fused Blackwell MXFP8 SwiGLU verify matmul for `M = 5..16`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mxfp8_verify_swiglu",
    sizes = self.dims,
    work = 2 * self.dims[0] * self.dims[1] * self.dims[2],
    accepts = match input {
        0 => x_accepts(self.x_bf16, form),
        1 | 2 => form.name() == self.form.name(),
        _ => false,
    },
    emits = x_accepts(self.y_bf16, form),
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, sg_smem_bytes(self.dims[2], self.ks, self.form.name() == "mxfp8p"), THREADS)
    },
    order = Order::PerConfig,
    source = sg_src(self),
    launches = sg_launches,
    shape = Shape::grid((2 * self.dims[1].div_ceil(BN) * self.ks, 1), THREADS),
    load = sg_load,
    load_key = load_key((
        (self.dims, self.ks, self.x_bf16, self.y_bf16),
        (
            self.mid_bf16,
            self.clamp_lim > 0.0,
            self.form.name(),
            self.evict,
            self.min_blocks,
            self.early,
        ),
    )),
    pdl,
    unproven,
)]
struct CudaMxfp8VerifySwiglu {
    dims: [usize; 3],
    ks: usize,
    x_bf16: bool,
    y_bf16: bool,
    mid_bf16: u8,
    clamp_lim: f32,
    form: &'static dyn Stored,
    evict: Option<u32>,
    min_blocks: Option<u32>,
    early: bool,
}

fn sg_smem_bytes(k: usize, ks: usize, planar: bool) -> usize {
    smem_bytes(k, ks, planar) + if ks == 1 { 16 } else { 0 }
}

fn sg_entry(m: usize, planar: bool) -> &'static str {
    match (m <= 8, planar) {
        (true, false) => "cuda_mxfp8_verify_swiglu_m8",
        (false, false) => "cuda_mxfp8_verify_swiglu_m16",
        (true, true) => "cuda_mxfp8p_verify_swiglu_m8",
        (false, true) => "cuda_mxfp8p_verify_swiglu_m16",
    }
}

fn sg_src(k: &CudaMxfp8VerifySwiglu) -> Source {
    let planar = k.form.name() == "mxfp8p";
    let mut defs = Vec::new();
    for (on, name) in [
        (true, "MV_NO_ENTRIES"),
        (true, "MV_PLAIN"),
        (k.dims[2].is_multiple_of(512), "MV_K512"),
        (one_chunk(k.dims[2], k.ks), "MV_ONE_CHUNK"),
        (k.early, "MV_EARLY"),
        (planar, "MV_PLANAR"),
    ] {
        defs.extend(on.then_some((name, 1)));
    }
    if k.mid_bf16 != 0 {
        defs.push(("MV_SG_MID_BF16", usize::from(k.mid_bf16)));
    }
    defs.extend(k.evict.map(|v| ("MV_EVICT", v as usize)));
    if let Some(blk) = k.min_blocks {
        let name = if k.dims[0] <= 8 {
            "MV_SK_M8_BLK"
        } else {
            "MV_SK_M16_BLK"
        };
        defs.push((name, blk as usize));
    }
    let io = io_defs(defs, k.x_bf16, k.y_bf16, false);
    swiglu_source_with(sg_entry(k.dims[0], planar), io)
}

fn sg_launches(k: &CudaMxfp8VerifySwiglu, step: &Step) -> Vec<Launch> {
    let [m, n, kk] = k.dims;
    let args = [
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::count(m),
        Arg::count(n),
        Arg::count(kk),
        Arg::count(k.ks),
        step.out_at(1),
        step.out_at(2),
        Arg::value(&k.clamp_lim),
    ]
    .into();
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

fn sg_load(k: &CudaMxfp8VerifySwiglu, _: usize) -> Option<Load> {
    let (m, n, kk) = (k.dims[0], k.dims[1], k.dims[2]);
    let nb = n.div_ceil(BN);
    let groups = 2 * nb * k.ks;
    let (x_e, y_e) = (if k.x_bf16 { 2 } else { 4 }, if k.y_bf16 { 2 } else { 4 });
    let w_bytes = k.form.bytes(n * kk) as f64;
    let sk_bytes = (4 * 2 * k.ks * m * nb * BN) as f64;
    let reads = vec![w_bytes, w_bytes, (x_e * m * kk) as f64, sk_bytes];
    let written = (y_e * m * n) as f64 + sk_bytes;
    let (m_pad, k512) = (if m <= 8 { 8 } else { 16 }, kk.is_multiple_of(512));
    let planar = k.form.name() == "mxfp8p";
    let fast = k512 || planar;
    let trips = (kk as f64 / (512.0 * k.ks as f64)).max(1.0);
    let nt = if m <= 8 { 1.0 } else { 2.0 };
    let x_loads = 8.0 * nt * (m as f64 / m_pad as f64);
    let w_loads = if fast { 4.125 } else { 4.25 };
    let pe = (m * BN) as f64 / (THREADS as f64 * trips);
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips,
        trip: Ops {
            float: 8.0 * nt + pe,
            int: 8.0 + if fast { 4.0 } else { 8.0 },
            special: 1.0 / (THREADS as f64 * trips),
            loads: w_loads + x_loads,
            stores: pe,
            width: (w_loads * 16.0 + x_loads * (4 * x_e) as f64) / (w_loads + x_loads),
            fresh: 1.0,
            shared: if fast { 4.0 } else { 6.0 },
            held: if m <= 8 { 96.0 } else { 113.0 },
            fp8_flops: (2 * BN * m_pad * 512 / THREADS) as f64,
            ..Ops::default()
        },
        reads,
        written,
        flight: 512.0,
        group_bytes: sg_smem_bytes(kk, k.ks, planar) as f64,
    })
}

fn check_sg_bounds(m: usize, n: usize, k: usize, ks: usize) -> Option<()> {
    check_bounds(m, n, k, ks)?;
    let nb = n.div_ceil(BN);
    let ks2 = ks.checked_mul(2)?;
    i32::try_from(nb.checked_mul(ks2)?).ok()?;
    ks2.checked_mul(m)?
        .checked_mul(nb)?
        .checked_mul(BN)?
        .checked_mul(4)?;
    Some(())
}

struct SwigluSite {
    x_t: T,
    w_gate: T,
    w_up: T,
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    mid_bf16: u8,
    clamp_lim: f32,
    form: &'static dyn Stored,
}

fn peel_up_clamp(tree: &Tree, at: T, lim: f32) -> Option<(T, bool)> {
    let eps = 1e-6;
    let n1 = tree.node(at);
    let b1 = plain_bf16(n1.form)?;
    let mid = match n1.term {
        Term::Stage(Stage::Max(lo)) if (lo + lim).abs() <= eps => *n1.args.first()?,
        Term::Stage(Stage::Min(hi)) if (hi - lim).abs() <= eps => *n1.args.first()?,
        _ => return None,
    };
    if tree.root(mid) {
        return None;
    }
    let n2 = tree.node(mid);
    let b2 = plain_bf16(n2.form)?;
    let ok = match (&n1.term, &n2.term) {
        (Term::Stage(Stage::Max(_)), Term::Stage(Stage::Min(hi))) => (hi - lim).abs() <= eps,
        (Term::Stage(Stage::Min(_)), Term::Stage(Stage::Max(lo))) => (lo + lim).abs() <= eps,
        _ => false,
    };
    ok.then(|| Some((*n2.args.first()?, b1 || b2))).flatten()
}

fn match_swiglu(tree: &Tree, at: T) -> Option<SwigluSite> {
    if tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    if a == b {
        return None;
    }
    for (silu_t, up_out) in [(a, b), (b, a)] {
        if tree.root(silu_t) || tree.root(up_out) {
            continue;
        }
        let s_node = tree.node(silu_t);
        if s_node.term != Term::Stage(Stage::Act(Act::Silu)) {
            continue;
        }
        let [g_in] = s_node.args[..] else {
            continue;
        };
        if tree.root(g_in) {
            continue;
        }
        let (gate_t, up_t, clamp_lim, gc_bf16, uc_bf16) = match tree.node(g_in).term {
            Term::Stage(Stage::Min(hi)) if hi.is_finite() && hi > 0.0 => {
                let Some(gc_b) = plain_bf16(tree.node(g_in).form) else {
                    continue;
                };
                let [gmat] = tree.node(g_in).args[..] else {
                    continue;
                };
                let Some((umat, uc_b)) = peel_up_clamp(tree, up_out, hi) else {
                    continue;
                };
                if tree.root(gmat) || tree.root(umat) {
                    continue;
                }
                (gmat, umat, hi, gc_b, uc_b)
            }
            _ => (g_in, up_out, 0.0f32, false, false),
        };
        let (g_node, u_node) = (tree.node(gate_t), tree.node(up_t));
        if g_node.term != Term::Op(Op::Matmul) || u_node.term != Term::Op(Op::Matmul) {
            continue;
        }
        let ([x_g, w_gate], [x_u, w_up]) = (g_node.args.as_slice(), u_node.args.as_slice()) else {
            continue;
        };
        if x_g != x_u || !tree.leaf(*w_gate) || !tree.leaf(*w_up) {
            continue;
        }
        let (wg_node, wu_node) = (tree.node(*w_gate), tree.node(*w_up));
        if wu_node.form.name() != wg_node.form.name() || wg_node.shape != wu_node.shape {
            continue;
        }
        let [n, k] = wg_node.shape[..] else {
            continue;
        };
        if n == 0 || k == 0 || !k.is_multiple_of(32) || !is_mx8_form(wg_node.form, k) {
            continue;
        }
        let Some(x_bf16) = plain_bf16(tree.node(*x_g).form) else {
            continue;
        };
        let (Some(g_bf16), Some(s_bf16), Some(u_bf16)) = (
            plain_bf16(g_node.form),
            plain_bf16(s_node.form),
            plain_bf16(u_node.form),
        ) else {
            continue;
        };
        let x_elems = tree.elements(*x_g);
        if !x_elems.is_multiple_of(k) {
            continue;
        }
        let m = x_elems / k;
        if !(MIN_M..=MAX_M).contains(&m)
            || tree.elements(at) != m.checked_mul(n)?
            || has_blocking_knobs(tree, m, n, k)
        {
            continue;
        }
        let mid = u8::from(g_bf16)
            | (u8::from(s_bf16) << 1)
            | (u8::from(u_bf16) << 2)
            | (u8::from(gc_bf16) << 3)
            | (u8::from(uc_bf16) << 4);
        return Some(SwigluSite {
            x_t: *x_g,
            w_gate: *w_gate,
            w_up: *w_up,
            m,
            n,
            k,
            x_bf16,
            mid_bf16: mid,
            clamp_lim,
            form: wg_node.form,
        });
    }
    None
}

fn propose_swiglu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = plain_bf16(writable(tree.node(at).form))?;
    let SwigluSite {
        x_t,
        w_gate,
        w_up,
        m,
        n,
        k,
        x_bf16,
        mid_bf16,
        clamp_lim,
        form,
    } = match_swiglu(tree, at)?;
    let tune = VerifyTune::at(&tree.knobs, plan_target(tree, m));
    let ks = pick_ks(n, k, &tune);
    check_sg_bounds(m, n, k, ks)?;
    let min_blocks = match m <= 8 {
        true => tune.sk_m8_min_blocks(),
        false => tune.sk_m16_min_blocks(),
    }
    .map(|v| v as u32);
    let kernel = CudaMxfp8VerifySwiglu {
        dims: [m, n, k],
        ks,
        x_bf16,
        y_bf16,
        mid_bf16,
        clamp_lim,
        form,
        evict: tune.evict().map(|v| v as u32),
        min_blocks,
        early: tree.weighed(w_gate) && tree.weighed(w_up),
    };
    let nb = n.div_ceil(BN);
    let draft = Draft::new(kernel, [x_t, w_gate, w_up], m * n)
        .scratch(2 * ks * m * nb * BN)
        .counters(nb);
    Some(vec![draft])
}

cuda_rule!("cuda_mxfp8_verify_swiglu", propose_swiglu);
