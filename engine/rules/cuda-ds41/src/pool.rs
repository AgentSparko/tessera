//! CUDA rules for DeepSeek-V4.1 `Op::PoolKv` and `Op::CacheComp`.

use crate::{LOCAL, fmt_code};
use tessera_cuda_attention::{io_match, kept_stride, page_shift, plain_io};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::{Load as Stored, kv_read};
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Read,
    Shape, Source, Step, T, Term, Tree, load_key,
};

const POOL_SRC: &str = include_str!("pool.cu");
const THREADS: usize = 128;

tessera_device::device_module!(ds41_pool_mod = Cuda("ds41_pool.cu", POOL_SRC, LOCAL));

fn pool_source(entry: &'static str) -> Source {
    let text = ds41_pool_mod();
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

fn pool_entry(k: &Ds41PoolStep) -> &'static str {
    if !k.ragged {
        "tessera_ds41_pool_fwd"
    } else if k.rows.most() > 1 {
        "tessera_ds41_pool_par"
    } else {
        "tessera_ds41_pool_serial"
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_ds41_pool",
    sizes = [self.seqs, self.rows.most(), self.dim],
    work = self.rows.most() * self.dim,
    accepts = p_accepts,
    emits = p_emits,
    needs = needs(Backend::Cuda, 0, THREADS),
    order = Order::PerConfig,
    source = pool_source(pool_entry(self)),
    launches = p_launches,
    commit = p_commit,
    load = p_load,
    load_key = load_key((self.seqs, self.rows, self.ratio, self.dim, self.ragged, self.keeping as u8, self.val_bf16, self.norm_bf16, self.out_bf16)),
    unproven,
)]
struct Ds41PoolStep {
    ragged: bool,
    keeping: Keeping,
    seqs: usize,
    rows: Extent,
    ratio: usize,
    dim: usize,
    eps: f32,
    val_bf16: bool,
    norm_bf16: bool,
    out_bf16: bool,
}

fn p_accepts(k: &Ds41PoolStep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 => io_match(k.val_bf16, form),
        2 => io_match(k.norm_bf16, form),
        3 | 4 => k.ragged && form.name() == "u32",
        5 => k.ragged && form.name() == "f32",
        _ => false,
    }
}

fn p_emits(k: &Ds41PoolStep, form: &dyn Stored) -> bool {
    io_match(k.out_bf16, form)
}

fn p_commit(k: &Ds41PoolStep) -> Option<KernelRef> {
    k.ragged
        .then(|| k.keeping.twin(|keeping| Ds41PoolStep { keeping, ..*k }))
        .flatten()
}

fn p_launches(k: &Ds41PoolStep, step: &Step) -> Vec<Launch> {
    if !k.ragged {
        return vec![Launch {
            args: vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.out(),
                Arg::count(k.seqs),
                Arg::size(k.rows),
                Arg::count(k.ratio),
                Arg::count(k.dim),
                Arg::value(&k.eps),
                Arg::count(usize::from(k.val_bf16)),
                Arg::count(usize::from(k.norm_bf16)),
                Arg::count(usize::from(k.out_bf16)),
            ],
            shape: Shape::grid(((k.seqs * k.rows.most()).max(1), 1), THREADS),
        }];
    }
    let rows_arg = Arg::size(k.keeping.rows(k.rows));
    let tail = |extra: Option<usize>| {
        let mut args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(5),
            k.keeping.keep(step),
            step.out(),
        ];
        if let Some(flag) = extra {
            args.push(Arg::count(flag));
        }
        args.extend([
            Arg::count(k.seqs),
            rows_arg.clone(),
            Arg::count(k.ratio),
            Arg::count(k.dim),
            Arg::value(&k.eps),
            Arg::count(usize::from(k.val_bf16)),
            Arg::count(usize::from(k.norm_bf16)),
            Arg::count(usize::from(k.out_bf16)),
        ]);
        args
    };
    if k.rows.most() > 1 {
        vec![
            Launch {
                args: tail(Some(0)),
                shape: Shape::grid((k.rows.most().max(1), 1), THREADS),
            },
            Launch {
                args: tail(Some(1)),
                shape: Shape::grid((k.seqs.max(1), 1), THREADS),
            },
        ]
    } else {
        vec![Launch {
            args: tail(None),
            shape: Shape::grid((k.seqs.max(1), 1), THREADS),
        }]
    }
}

fn p_load(k: &Ds41PoolStep, _: usize) -> Option<Load> {
    let bytes = (k.rows.most() * k.dim * 4 * 2) as f64;
    Some(Load {
        threads: k.rows.most().max(k.seqs).max(1) * THREADS,
        group: THREADS,
        trips: 1.0,
        trip: Ops::default(),
        reads: vec![bytes],
        written: bytes,
        ..Default::default()
    })
}

fn check_pool(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let Term::Op(Op::PoolKv(cfg)) = &node.term else {
        return None;
    };
    let (kv, gate, norm) = (node.args[0], node.args[1], node.args[2]);
    if !plain_io(tree.node(kv).form) {
        return Some(Err("ds41 pool kv form must be f32 or bf16".into()));
    }
    let val_bf16 = tree.node(kv).form.name() == "bf16";
    if !io_match(val_bf16, tree.node(gate).form) {
        return Some(Err("ds41 pool gate form must match kv".into()));
    }
    if !plain_io(tree.node(norm).form) {
        return Some(Err("ds41 pool norm form must be f32 or bf16".into()));
    }
    let norm_bf16 = tree.node(norm).form.name() == "bf16";
    if !plain_io(node.form) {
        return Some(Err("ds41 pool out form must be f32 or bf16".into()));
    }
    let out_bf16 = node.form.name() == "bf16";
    let (seqs, rows, dim, out_len, reads) = if let Some(st) = cfg.state {
        let &[r, d] = &tree.node(kv).shape[..] else {
            return None;
        };
        let s = tree.fixed_kept(st)?[0];
        (
            s,
            tree.node(kv).extents[0],
            d,
            r * d,
            vec![
                Read::Node(kv),
                Read::Node(gate),
                Read::Node(norm),
                Read::Node(node.args[3]),
                Read::Node(node.args[4]),
                Read::Kept(st),
            ],
        )
    } else {
        let &[s, c, d] = &tree.node(kv).shape[..] else {
            return None;
        };
        if tree.node(kv).extents[0].runtime() {
            return None;
        }
        (
            s,
            tree.node(kv).extents[1],
            d,
            s * c * d,
            vec![Read::Node(kv), Read::Node(gate), Read::Node(norm)],
        )
    };
    let step = Ds41PoolStep {
        ragged: cfg.state.is_some(),
        keeping: if cfg.state.is_some() {
            tree.keeping()
        } else {
            Keeping::Stores
        },
        seqs,
        rows,
        ratio: cfg.ratio as usize,
        dim,
        eps: cfg.eps,
        val_bf16,
        norm_bf16,
        out_bf16,
    };
    Some(Ok(vec![Draft::new(step, reads, out_len)]))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_ds41_cache_comp",
    sizes = [self.seqs, self.rows.most(), self.dim],
    work = self.rows.most() * self.dim,
    accepts = cc_accepts,
    emits = cc_emits,
    needs = cc_needs(),
    order = Order::PerConfig,
    source = pool_source("tessera_ds41_cache_comp"),
    launches = cc_launches,
    load = cc_load,
    load_key = load_key((self.seqs, self.rows, self.context, self.ratio, self.dim, self.kept.name(), self.sparse, self.src_fmt, self.kept_fmt)),
    unproven,
)]
struct Ds41CacheCompStep {
    seqs: usize,
    rows: Extent,
    live_ctx: Extent,
    context: usize,
    ratio: usize,
    dim: usize,
    kept: &'static dyn Layout,
    sparse: bool,
    src_fmt: u8,
    kept_fmt: u8,
}

fn cc_needs() -> Needs {
    needs(Backend::Cuda, 0, THREADS)
}

fn cc_accepts(k: &Ds41CacheCompStep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => fmt_code(form.name()) == Some(k.src_fmt),
        1 | 2 => form.name() == "u32",
        3 => fmt_code(form.name()) == Some(k.kept_fmt),
        _ => false,
    }
}

fn cc_emits(_: &Ds41CacheCompStep, form: &dyn Stored) -> bool {
    plain_io(form)
}

fn cc_launches(k: &Ds41CacheCompStep, step: &Step) -> Vec<Launch> {
    let table = step
        .kept_for(k.kept, !k.sparse)
        .unwrap_or_else(|| step.read(1));
    let pshift = page_shift(k.kept);
    let ctx_param = kept_stride(k.kept, k.context).map_or(k.context, |(s, _)| s);
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
            table,
            Arg::count(k.seqs),
            Arg::size(k.rows),
            Arg::size(k.live_ctx),
            Arg::count(ctx_param),
            Arg::count(pshift),
            Arg::count(k.ratio),
            Arg::count(k.dim),
            Arg::count(k.src_fmt as usize),
            Arg::count(k.kept_fmt as usize),
        ],
        shape: Shape::grid((k.rows.most().max(1), 1), THREADS),
    }]
}

fn cc_load(k: &Ds41CacheCompStep, _: usize) -> Option<Load> {
    let bytes = (k.rows.most() * k.dim * 2) as f64;
    Some(Load {
        threads: k.rows.most().max(1) * THREADS,
        group: THREADS,
        trips: 1.0,
        trip: Ops::default(),
        reads: vec![bytes],
        written: bytes,
        ..Default::default()
    })
}

fn check_cache_comp(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let Term::Op(Op::CacheComp(cfg)) = &node.term else {
        return None;
    };
    let [src, slots, pos] = node.args[..] else {
        return None;
    };
    let &[_, dim] = &tree.node(src).shape[..] else {
        return None;
    };
    let (_, kept, context) = tree.kept_layout(cfg.kept)?;
    if !matches!(kept.name(), "dense" | "paged" | "paged16") {
        return Some(Err(format!("ds41 cache_comp layout {}", kept.name())));
    }
    let sh = tree.fixed_kept(cfg.kept)?;
    let Some(src_fmt) = fmt_code(tree.node(src).form.name()) else {
        return Some(Err("ds41 cache_comp src form unsupported".into()));
    };
    let kform = kv_read(tree.kept_row_form(cfg.kept));
    let Some(kept_fmt) = fmt_code(kform.name()) else {
        return Some(Err(format!("ds41 cache_comp kept form {}", kform.name())));
    };
    if kept_fmt == 4 && (!(dim / cfg.ratio as usize).is_multiple_of(16) || !dim.is_multiple_of(16))
    {
        return Some(Err("ds41 cache_comp nvfp4 requires 16-aligned width".into()));
    }
    let step = Ds41CacheCompStep {
        seqs: sh[0],
        rows: tree.node(src).extents[0],
        live_ctx: node.extents[1],
        context,
        ratio: cfg.ratio as usize,
        dim,
        kept,
        sparse: tree.is_sparse_kept(cfg.kept),
        src_fmt,
        kept_fmt,
    };
    Some(Ok(vec![Draft::new(
        step,
        vec![
            Read::Node(src),
            Read::Node(slots),
            Read::Node(pos),
            Read::Kept(cfg.kept),
        ],
        1,
    )]))
}

cuda_rule!("fast_ds41_pool", check = check_pool);
cuda_rule!("fast_ds41_cache_comp", check = check_cache_comp);
