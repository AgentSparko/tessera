//! Native Metal MMA FlashAttention-2 over whole sequences.

use tessera_graph::{Op, Order, View};
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Attn, Compute, Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Term, Tree,
    plan_target, sites,
};

const THREADS: usize = 256;
const WARPS: usize = 8;
const LACKS: &[Backend] = Backend::Metal.others();
/// Low default guess so Metal prefers native whole-sequence attention.
const GUESS: f64 = 1.0e-12;

crate::metal_module! {
    kernel = "flash_metal",
    file = "flash_metal.metal",
    rule = "flash_metal",
    check = propose,
    define = threads: FM_THREADS = 256,
}

macro_rules! fm_entries {
    ($($w:literal),* $(,)?) => {
        &[$(($w, [
            concat!("fm_", stringify!($w), "_f32_f32_f32"),
            concat!("fm_", stringify!($w), "_f32_f32_bf16"),
            concat!("fm_", stringify!($w), "_f32_bf16_f32"),
            concat!("fm_", stringify!($w), "_f32_f16_f32"),
            concat!("fm_", stringify!($w), "_bf16_bf16_bf16"),
            concat!("fm_", stringify!($w), "_bf16_bf16_f32"),
            concat!("fm_", stringify!($w), "_f32_exact"),
        ])),*]
    };
}

const ENTRIES: &[(usize, [&str; 7])] = fm_entries!(64, 72, 80, 96, 128, 256, 512);

/// Returns `(bq, bk, d_warps, kv_rows, double_kv)` for `(width, exact)`.
fn tile_cfg(width: usize, exact: bool) -> (usize, usize, usize, usize, bool) {
    let dw = (width / 128).clamp(1, 4);
    let bq = (WARPS / dw) * 8;
    if exact {
        (bq, 32, dw, 8, false)
    } else if dw == 1 {
        (bq, 32, 1, 32, true)
    } else if dw == 2 {
        (bq, 32, 2, 16, false)
    } else {
        (bq, 16, 4, 8, false)
    }
}

fn find_entry(width: usize, q: &str, kv: &str, out: &str, exact: bool) -> Option<&'static str> {
    let idx = match (q, kv, out, exact) {
        ("f32", "f32", "f32", true) => 6,
        ("f32", "f32", "f32", false) => 0,
        ("f32", "f32", "bf16", _) => 1,
        ("f32", "bf16", "f32", _) => 2,
        ("f32", "f16", "f32", _) => 3,
        ("bf16", "bf16", "bf16", _) => 4,
        ("bf16", "bf16", "f32", _) => 5,
        _ => return None,
    };
    let (_, names) = ENTRIES.iter().find(|(w, _)| *w == width)?;
    Some(names[idx])
}

fn smem_bytes(width: usize, exact: bool) -> usize {
    let (bq, bk, dw, kvr, dbl) = tile_cfg(width, exact);
    let (elem, pad) = if exact { (4, 4) } else { (2, 8) };
    let (stride, ps_s, qw) = (width + pad, bk + 4, WARPS / dw);
    let kv = if dbl { 2 * bk } else { kvr } * stride * elem;
    kv + bq * ps_s * elem + (qw * 64 + qw + bq * 2) * 4
}

fn slice_source(tree: &Tree, at: T, rows: usize, width: usize) -> (T, usize, usize) {
    let mut cur = at;
    while !tree.root(cur) && matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_)))) {
        cur = tree.node(cur).args[0];
    }
    let Term::Op(Op::View(View::Slice { axis, start, len })) = &tree.node(cur).term else {
        return (at, width, 0);
    };
    if tree.root(cur) {
        return (at, width, 0);
    }
    let base = tree.node(cur).args[0];
    let dims = &tree.node(base).shape;
    let stride = dims.last().copied().unwrap_or(0);
    let same_layout = (*axis as usize) + 1 == dims.len()
        && tree.node(base).form.name() == tree.node(at).form.name()
        && tree.elements(base) == rows * stride
        && stride.is_multiple_of(4);
    let (Some(col), Some(span)) = (
        tree.eval(start).and_then(|v| usize::try_from(v).ok()),
        tree.eval(len).and_then(|v| usize::try_from(v).ok()),
    ) else {
        return (at, width, 0);
    };
    if same_layout && span == width && col.is_multiple_of(4) && col + width <= stride {
        (base, stride, col)
    } else {
        (at, width, 0)
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "flash_metal",
    sizes = self.a.sizes(),
    work = self.a.seqs * self.a.heads * self.a.queries * self.a.seen() * self.a.width,
    guess = GUESS,
    accepts = accepts,
    emits = emits,
    needs = needs(self),
    order = Order::PerConfig,
    source = PORT.source(self.tune, self.entry),
    launches = launches,
    load = load,
    load_key = tessera_lower::load_key((
        self.a.load_key(),
        self.scale.to_bits(),
        self.q_form.name(),
        self.strides,
        self.cols,
        self.exact,
        self.picks,
    )),
)]
struct FlashMetal {
    a: Attn,
    scale: f32,
    q_form: &'static dyn Stored,
    strides: [usize; 3],
    cols: [usize; 3],
    exact: bool,
    picks: usize,
    entry: &'static str,
    tune: base::Tune,
}

fn emits(k: &FlashMetal, form: &dyn Stored) -> bool {
    form.name() == k.a.out_form.name()
}

fn accepts(k: &FlashMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.q_form.name(),
        1 => form.name() == k.a.k_form.name(),
        2 => form.name() == k.a.v_form.name(),
        3 if k.picks > 0 => !form.narrow(),
        _ => false,
    }
}

fn needs(k: &FlashMetal) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: smem_bytes(k.a.width, k.exact),
        group_threads: THREADS,
        tile: true,
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn load(k: &FlashMetal, len: usize) -> Option<Load> {
    let a = &k.a;
    let (bq, bk, ..) = tile_cfg(a.width, k.exact);
    let blocks = a.queries.div_ceil(bq);
    let groups = blocks * a.heads * a.seqs;
    let keys = a.seen() as f64;
    let kv_eb = a.k_form.element_bytes();
    let kv_bytes = 2.0 * kv_eb * keys * (a.kv_heads * a.width) as f64 * (blocks * a.seqs) as f64;
    let q_bytes = k.q_form.element_bytes() * len as f64;
    let out_bytes = a.out_form.element_bytes() * len as f64;
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (keys / bk as f64).ceil(),
        reads: vec![q_bytes, kv_bytes / 2.0, kv_bytes / 2.0],
        written: out_bytes,
        flight: 256.0,
        group_bytes: smem_bytes(a.width, k.exact) as f64,
        ..Load::default()
    })
}

fn launches(k: &FlashMetal, step: &Step) -> Vec<Launch> {
    let a = &k.a;
    let (bq, ..) = tile_cfg(a.width, k.exact);
    let across = a.queries.div_ceil(bq) * a.heads;
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::value(&k.scale),
    ];
    args.extend(a.args());
    args.extend(a.reach());
    for i in 0..3 {
        args.push(Arg::count(k.strides[i]));
        args.push(Arg::count(k.cols[i]));
    }
    let ids = if k.picks > 0 {
        step.read(3)
    } else {
        step.read(0)
    };
    args.push(ids);
    args.push(Arg::count(k.picks));
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down: a.seqs,
            threads: THREADS,
        },
    }]
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let (site, listed) = if let Some(s) = tree
        .site::<sites::Attend>(at)
        .filter(|s| s.packed.is_none() && s.rows.is_none())
    {
        (s, None)
    } else {
        let (s, ids) = sites::Attend::listed(tree, at)?;
        let picks = *tree.node(ids).shape.last()?;
        if picks == 0 {
            return None;
        }
        (s, Some((ids, picks)))
    };
    let a = site.sizes;
    if a.k_form.name() != a.v_form.name() || a.kv_heads == 0 || !a.heads.is_multiple_of(a.kv_heads)
    {
        return None;
    }
    if a.keys.runtime() && a.seqs > 1 {
        return None;
    }
    let all_f32 =
        site.q_form.name() == "f32" && a.k_form.name() == "f32" && a.out_form.name() == "f32";
    let exact = all_f32 && tree.compute_at(at) != Compute::Bf16;
    let entry = find_entry(
        a.width,
        site.q_form.name(),
        a.k_form.name(),
        a.out_form.name(),
        exact,
    )?;
    let (qw, kvw) = (a.heads * a.width, a.kv_heads * a.width);
    let (q, qs, qc) = if a.seqs == 1 {
        slice_source(tree, site.q, a.queries, qw)
    } else {
        (site.q, qw, 0)
    };
    let (k, ks, kc, v, vs, vc) = if a.seqs == 1 && !a.keys.runtime() {
        let (k, ks, kc) = slice_source(tree, site.k, a.keys.most(), kvw);
        let (v, vs, vc) = slice_source(tree, site.v, a.keys.most(), kvw);
        (k, ks, kc, v, vs, vc)
    } else {
        (site.k, kvw, 0, site.v, kvw, 0)
    };
    let kernel = FlashMetal {
        a,
        scale: site.scale,
        q_form: site.q_form,
        strides: [qs, ks, vs],
        cols: [qc, kc, vc],
        exact,
        picks: listed.map_or(0, |(_, p)| p),
        entry,
        tune: port.tune(&tree.knobs, &plan_target(tree, a.queries)),
    };
    let mut reads = vec![q, k, v];
    if let Some((ids, _)) = listed {
        reads.push(ids);
    }
    Some(vec![Draft::new(kernel, reads, a.seqs * site.out())])
}
