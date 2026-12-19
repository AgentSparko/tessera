//! Native Metal parallel incremental QSA block-key update.

use crate::indexer_metal::kept_params;
use tessera_graph::{DType, Op, Order};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
};

const THREADS: usize = 128;
const MAX_DIM: usize = 512;
const SMEM: usize = MAX_DIM * 4 + 64;
const GUESS: f64 = 1.0e-13;
const SOURCE: &str = concat!(
    include_str!("kv.metal"),
    "\n",
    include_str!("qsa_keys_metal.metal")
);

#[derive(Clone, Copy, Debug)]
struct KeysSite {
    rows: usize,
    rows_ext: Extent,
    keys: Extent,
    dim: usize,
    compress: usize,
    rotary: usize,
    theta: f32,
    eps: f32,
    layout: &'static dyn Layout,
    context: usize,
    k_form: &'static dyn Stored,
    kn_bf16: bool,
    bk_bf16: bool,
    mrope: Option<([usize; 3], bool, usize, usize)>,
}

impl KeysSite {
    fn k_fmt(&self) -> u32 {
        match self.k_form.name() {
            "fp8" => 2,
            "bf16" => 1,
            _ => 0,
        }
    }

    fn flags(&self, kept_mode: usize) -> usize {
        kept_mode
            | ((self.k_fmt() as usize) << 2)
            | (usize::from(self.kn_bf16) << 4)
            | (usize::from(self.bk_bf16) << 5)
            | (usize::from(self.mrope.is_some()) << 6)
            | (usize::from(self.mrope.is_some_and(|m| m.1)) << 7)
    }
}

/// Parallel Metal incremental block-key pool, RMSNorm and RoPE/mRoPE.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_keys_metal",
    sizes = [self.0.rows, self.0.dim, self.0.compress],
    work = self.0.rows * self.0.dim * self.0.compress,
    guess = GUESS,
    accepts = keys_accepts,
    emits = f32_out,
    needs = Needs::metal(THREADS, SMEM),
    order = Order::PerConfig,
    source = Source::metal(SOURCE, "qs_keys_inc"),
    launches = keys_launches,
    load = keys_load,
    load_key = tessera_lower::load_key((
        self.0.rows,
        self.0.dim,
        self.0.compress,
        self.0.rotary,
        self.0.k_form.name(),
        self.0.kn_bf16,
        self.0.bk_bf16,
        self.0.mrope.is_some(),
        self.0.layout.name(),
    )),
)]
struct MetalQsaKeysInc(KeysSite);

fn f32_out<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn keys_accepts(k: &MetalQsaKeysInc, input: usize, form: &dyn Stored) -> bool {
    let s = &k.0;
    match input {
        0 => form.name() == s.k_form.name(),
        1 => (form.name() == "bf16") == s.kn_bf16 && matches!(form.name(), "f32" | "bf16"),
        2 | 3 => !form.narrow(),
        4 => (form.name() == "bf16") == s.bk_bf16 && matches!(form.name(), "f32" | "bf16"),
        5 if s.mrope.is_some() => form.dtype() == DType::U32,
        _ => false,
    }
}

fn keys_load(k: &MetalQsaKeysInc, _: usize) -> Option<Load> {
    let s = &k.0;
    let k_b = match s.k_fmt() {
        2 => 1,
        1 => 2,
        _ => 4,
    };
    let bk_b = if s.bk_bf16 { 2 } else { 4 };
    Some(Load {
        threads: s.rows.max(1) * THREADS,
        group: THREADS,
        trips: s.compress as f64,
        reads: vec![
            (s.rows * s.compress * s.dim * k_b) as f64,
            (s.dim * if s.kn_bf16 { 2 } else { 4 }) as f64,
        ],
        written: (s.rows * s.dim * bk_b) as f64,
        flight: 256.0,
        group_bytes: SMEM as f64,
        ..Load::default()
    })
}

fn keys_launches(k: &MetalQsaKeysInc, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let (mode, param, shift, mask) =
        kept_params(s.layout, s.context).expect("verified qsa_keys_metal layout");
    let table = step
        .kept_for(s.layout, true)
        .unwrap_or_else(|| step.read(2));
    let mrope = if s.mrope.is_some() {
        step.read(5)
    } else {
        step.read(2)
    };
    let ([s0, s1, s2], _, axes, mrope_stride) = s.mrope.unwrap_or(([0, 0, 0], false, 0, 0));
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        mrope,
        table,
        step.out(),
        Arg::value(&s.theta),
        Arg::value(&s.eps),
        Arg::size(s.rows_ext),
        Arg::size(s.keys),
    ];
    let counts = [
        s.dim,
        s.compress,
        s.rotary,
        param,
        shift,
        mask,
        s.flags(mode),
        axes,
        s0,
        s1,
        s2,
        mrope_stride,
    ];
    args.extend(counts.map(Arg::count));
    let shape = Shape::Grid {
        across: s.rows.max(1),
        down: 1,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

/// Replaces a cached incremental `qsa_keys` draft with `qsa_keys_metal` when supported.
pub(crate) fn keys_draft(tree: &Tree, at: T, generic: &Draft) -> Option<Draft> {
    let node = tree.node(at);
    let Term::Op(Op::Qsa(op)) = node.term else {
        return None;
    };
    if !op.ragged || op.block_cache.is_none() {
        return None;
    }
    let Some(Read::Kept(bk)) = generic.reads.get(4) else {
        return None;
    };
    let (q, k, kn) = (node.args[0], node.args[1], node.args[2]);
    let &[seqs, _, dim] = &tree.node(k).shape[..] else {
        return None;
    };
    let &[rows, _, _] = &tree.node(q).shape[..] else {
        return None;
    };
    let compress = op.compress as usize;
    if dim == 0 || dim > MAX_DIM || compress == 0 || !dim.is_multiple_of(compress) {
        return None;
    }
    let (_, layout, context) = tree.kept_layout(*bk)?;
    let known = match layout.name() {
        "dense" | "ring" => layout.page().is_none(),
        "paged" => layout.page() == Some(64),
        "paged16" => layout.page() == Some(16),
        _ => false,
    };
    if !known || layout.run(context) < compress {
        return None;
    }
    kept_params(layout, context)?;
    let k_form = plain(tree.node(k).form);
    if !matches!(k_form.name(), "f32" | "bf16" | "fp8") {
        return None;
    }
    let kn_form = plain(tree.node(kn).form);
    if !matches!(kn_form.name(), "f32" | "bf16") {
        return None;
    }
    let mrope = if let Some(mr) = op.mrope {
        let idx = op.mrope_arg()?;
        let mr_node = node.args[idx];
        let &[m_seqs, m_most, axes] = &tree.node(mr_node).shape[..] else {
            return None;
        };
        if m_seqs != seqs || axes == 0 || axes > 3 {
            return None;
        }
        let stride = if matches!(tree.node(mr_node).term, Term::Op(Op::Append(_))) {
            0
        } else {
            m_most
        };
        Some((
            mr.sections.map(|x| x as usize),
            mr.interleaved,
            axes,
            stride,
        ))
    } else {
        None
    };
    let site = KeysSite {
        rows,
        rows_ext: tree.node(q).extents[0],
        keys: tree.node(k).extents[1],
        dim,
        compress,
        rotary: op.rotary as usize,
        theta: op.theta,
        eps: op.eps,
        layout,
        context,
        k_form,
        kn_bf16: kn_form.name() == "bf16",
        bk_bf16: k_form.name() != "f32",
        mrope,
    };
    Some(Draft::new(MetalQsaKeysInc(site), generic.reads.clone(), 1))
}
