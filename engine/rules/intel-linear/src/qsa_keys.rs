//! Intel Xe2 QSA pooled block keys with norm and rotary.

use tessera_codegen::kept::{Dense, Layout};
use tessera_graph::{DType, Op, Order};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{
    Arg, Backend, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term,
    Tree,
};

const SOURCE: &str = include_str!("qsa_keys.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
/// Low guess so Intel prefers native key preparation.
const GUESS: f64 = 1.0e-12;

/// Kept row mapping of the key cache.
#[derive(Clone, Copy, Debug)]
struct Kept {
    layout: &'static dyn Layout,
    /// `0` dense, `1` paged, `2` ring, `3` interleaved.
    mode: usize,
    param: usize,
    shift: usize,
    mask: usize,
}

/// M-RoPE coordinates of each block key.
#[derive(Clone, Copy, Debug)]
struct Mr {
    axes: usize,
    sections: [usize; 3],
    interleaved: bool,
    stride: usize,
}

#[derive(Clone, Copy, Debug)]
struct KeysSite {
    seqs: usize,
    blocks: usize,
    dim: usize,
    compress: usize,
    rotary: usize,
    theta: f32,
    eps: f32,
    /// Static row bound, `0` for whole sequences.
    rows: usize,
    rows_ext: Extent,
    live_keys: Extent,
    cached: bool,
    kept: Kept,
    /// `0` f32, `1` bf16, `2` fp8 (e4m3).
    k_form: u8,
    kn_bf16: bool,
    out_bf16: bool,
    mrope: Option<Mr>,
}

impl KeysSite {
    /// Flags the kernel reads for forms and modes.
    fn flags(&self) -> usize {
        self.kept.mode
            | (usize::from(self.k_form == 1) << 2)
            | (usize::from(self.kn_bf16) << 3)
            | (usize::from(self.mrope.is_some()) << 4)
            | (usize::from(self.mrope.is_some_and(|m| m.interleaved)) << 5)
            | (usize::from(self.cached) << 6)
            | (usize::from(self.k_form == 2) << 7)
            | (usize::from(self.out_bf16) << 8)
    }

    fn k_name(&self) -> &'static str {
        match self.k_form {
            1 => "bf16",
            2 => "fp8",
            _ => "f32",
        }
    }
}

/// Work-group lanes: `dim` clamped to subgroup multiples.
fn keys_threads(dim: usize) -> usize {
    dim.clamp(32, 256).next_multiple_of(32).min(256)
}

/// Group memory for the SLM arrays, rounded to `ocloc` size.
fn keys_smem(s: &KeysSite) -> usize {
    let threads = keys_threads(s.dim);
    let raw = 4 * s.dim + 20 + 4 * s.dim.div_ceil(2) + 16 * s.dim + 4 * (threads / 32);
    raw.div_ceil(32) * 32
}

/// One source for each pooled width.
fn keys_source(dim: usize) -> Source {
    type Cache = std::sync::Mutex<std::collections::HashMap<usize, &'static str>>;
    static CACHE: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let text = *guard.entry(dim).or_insert_with(|| {
        let threads = keys_threads(dim);
        Box::leak(
            format!("#define QK_DIM {dim}u\n#define QK_THREADS {threads}u\n{SOURCE}")
                .into_boxed_str(),
        )
    });
    Source::only(Backend::Intel, text, "qk_keys")
}

/// Pools, normalizes and rotates block keys on Intel Xe2.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_keys",
    sizes = [self.0.seqs, self.0.blocks, self.0.dim, self.0.compress, self.0.rotary],
    work = if self.0.cached {
        self.0.rows * self.0.dim
    } else {
        self.0.seqs * self.0.blocks * self.0.dim * self.0.compress
    },
    guess = GUESS,
    accepts = keys_accepts,
    emits = keys_emits,
    needs = Needs {
        lanes: 0,
        group_bytes: keys_smem(&self.0),
        group_threads: keys_threads(self.0.dim),
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    },
    order = Order::PerConfig,
    source = keys_source(self.0.dim),
    launches = keys_launches,
    load = keys_load,
)]
struct IntelQsaKeys(KeysSite);

fn keys_accepts(k: &IntelQsaKeys, input: usize, form: &dyn Stored) -> bool {
    let s = &k.0;
    let key = s.k_name();
    match input {
        0 => form.name() == key,
        1 => form.name() == if s.kn_bf16 { "bf16" } else { "f32" },
        2 | 3 if !s.cached => true,
        4 if s.cached => form.name() == if s.out_bf16 { "bf16" } else { "f32" },
        i if i == 4 + usize::from(s.cached) && s.mrope.is_some() => form.name() == "u32",
        _ => !form.narrow(),
    }
}

fn keys_emits(k: &IntelQsaKeys, form: &dyn Stored) -> bool {
    if k.0.cached {
        form.name() == "f32"
    } else {
        form.name() == if k.0.out_bf16 { "bf16" } else { "f32" }
    }
}

fn keys_load(k: &IntelQsaKeys, _: usize) -> Option<Load> {
    let s = &k.0;
    let groups = if s.cached { s.rows } else { s.seqs * s.blocks };
    let threads = keys_threads(s.dim);
    let elem = match s.k_form {
        2 => 1.0,
        1 => 2.0,
        _ => 4.0,
    };
    let out_elem = if s.out_bf16 { 2.0 } else { 4.0 };
    let norm = if s.kn_bf16 { 2.0 } else { 4.0 };
    let pooled = elem * (s.dim * s.compress) as f64 * groups as f64;
    let mrope = if s.mrope.is_some() { 12.0 } else { 0.0 };
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: (s.dim.div_ceil(threads) as f64).max(1.0),
        reads: vec![pooled, norm * s.dim as f64],
        written: ((elem + out_elem) * s.dim as f64 + mrope) * groups as f64,
        flight: 256.0,
        ..Load::default()
    })
}

fn keys_launches(k: &IntelQsaKeys, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let table = step.kept_for(s.kept.layout, true);
    let mr = if s.mrope.is_some() {
        step.read(4 + usize::from(s.cached))
    } else {
        step.read(0)
    };
    let out = if s.cached { step.read(4) } else { step.out() };
    let jobs = if s.cached {
        Arg::size(s.rows_ext)
    } else {
        Arg::count(0)
    };
    let mr_count = |v: Option<usize>| Arg::count(v.unwrap_or(0));
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        out,
        table.unwrap_or_else(|| step.read(0)),
        mr,
        Arg::value(&s.theta),
        Arg::value(&s.eps),
        jobs,
        Arg::count(s.blocks),
        Arg::size(s.live_keys),
    ];
    args.extend([
        Arg::count(s.dim),
        Arg::count(s.compress),
        Arg::count(s.rotary),
        Arg::count(s.kept.param),
        Arg::count(s.kept.shift),
        Arg::count(s.kept.mask),
        Arg::count(s.flags()),
        mr_count(s.mrope.map(|m| m.stride)),
        mr_count(s.mrope.map(|m| m.axes)),
        mr_count(s.mrope.map(|m| m.sections[0])),
        mr_count(s.mrope.map(|m| m.sections[1])),
        mr_count(s.mrope.map(|m| m.sections[2])),
    ]);
    let shape = if s.cached {
        Shape::grid((s.rows, 1), keys_threads(s.dim))
    } else {
        Shape::grid((s.blocks, s.seqs), keys_threads(s.dim))
    };
    vec![Launch { args, shape }]
}

/// Keys site of a QSA node Intel can serve.
fn site(tree: &Tree, at: T, keys: &Draft) -> Option<KeysSite> {
    let node = tree.node(at);
    let Term::Op(Op::Qsa(op)) = node.term else {
        return None;
    };
    let (q, k, kn) = (node.args[0], node.args[1], node.args[2]);
    let &[seqs, most, dim] = &tree.node(k).shape[..] else {
        return None;
    };
    let (compress, rotary) = (op.compress as usize, op.rotary as usize);
    if compress == 0
        || dim == 0
        || !dim.is_multiple_of(compress)
        || rotary > dim
        || !rotary.is_multiple_of(2)
    {
        return None;
    }
    let cached = matches!(keys.reads.get(4), Some(Read::Kept(_)));
    let (rows, rows_ext) = if op.ragged {
        let &[r, _, _] = &tree.node(q).shape[..] else {
            return None;
        };
        (r, tree.node(q).extents[0])
    } else {
        let ke = tree.node(k).extents[1];
        if ke.runtime() || tree.kept.run(ke.most()) < ke.most() {
            return None;
        }
        (0, Extent::Fixed(0))
    };
    let live_keys = if op.ragged {
        tree.node(k).extents[1]
    } else {
        Extent::Fixed(most)
    };
    let (layout, context) = match &tree.node(k).term {
        Term::Op(Op::Append(ki)) => {
            let (_, l, c) = tree.kept_layout(*ki)?;
            (l, c)
        }
        _ => (&Dense as &'static dyn Layout, most),
    };
    let (mode, shift, mask) = match layout.page() {
        Some(page) if page.is_power_of_two() => (1, page.trailing_zeros() as usize, page - 1),
        Some(_) => return None,
        None if layout.name() == "dense" => (0, 0, 0),
        None if layout.name() == "ring" => (2, 0, 0),
        None if layout.name() == "interleaved" => (3, 0, 0),
        None => return None,
    };
    let param = *layout.values(seqs, context).first()? as usize;
    let k_name = plain(tree.node(k).form).name();
    let n_name = plain(tree.node(kn).form).name();
    let k_form = match k_name {
        "f32" => 0u8,
        "bf16" => 1u8,
        "fp8" => 2u8,
        _ => return None,
    };
    if !matches!(n_name, "f32" | "bf16") {
        return None;
    }
    let out_bf16 = cached && k_form != 0;
    let mrope = match op.mrope_arg() {
        Some(idx) => {
            let mr = node.args[idx];
            let &[m_seqs, m_most, axes] = &tree.node(mr).shape[..] else {
                return None;
            };
            if tree.node(mr).form.dtype() != DType::U32 || m_seqs != seqs {
                return None;
            }
            let stride = match &tree.node(mr).term {
                Term::Op(Op::Append(mi)) => {
                    let (_, ml, mc) = tree.kept_layout(*mi)?;
                    if ml.name() != layout.name() || mc != context || tree.is_sparse_kept(*mi) {
                        return None;
                    }
                    0
                }
                _ => m_most,
            };
            let sections = op.mrope.map(|m| m.sections.map(|x| x as usize))?;
            Some(Mr {
                axes,
                sections,
                interleaved: op.mrope.is_some_and(|m| m.interleaved),
                stride,
            })
        }
        None => None,
    };
    Some(KeysSite {
        seqs,
        blocks: most / compress,
        dim,
        compress,
        rotary,
        theta: op.theta,
        eps: op.eps,
        rows,
        rows_ext,
        live_keys,
        cached,
        kept: Kept {
            layout,
            mode,
            param,
            shift,
            mask,
        },
        k_form,
        kn_bf16: n_name == "bf16",
        out_bf16,
        mrope,
    })
}

pub(crate) fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let generic = tessera_attention::qsa::propose(tree, at)?;
    let keys = generic.first()?;
    if keys.kernel.name() != "qsa_keys" {
        return None;
    }
    let s = site(tree, at, keys)?;
    let len = if s.cached {
        1
    } else {
        s.seqs * s.blocks * s.dim
    };
    let mut drafts = vec![Draft::new(IntelQsaKeys(s), keys.reads.clone(), len)];
    drafts.extend(generic.into_iter().skip(1));
    Some(drafts)
}

tessera_device::device_rule!(INTEL_LACKS, "qsa_keys", propose);
