//! Native packed varlen FlashAttention-2 rules for CUDA and ROCm.

use tessera_device::{Backend, cuda_prefixed, cuda_rule, needs, rocm_rule};
use tessera_graph::{DimName, Mask, Op, Order, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::sites;
use tessera_lower::{
    Arg, Attn, Draft, Extent, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree,
};

tessera_lower::knob_table! {
    kernel "flash_packed_cuda" as CudaTune;
    min_blocks, knob 1..=5, unset;
}

tessera_lower::knob_table! {
    kernel "flash_packed_rocm" as RocmTune;
    waves_per_eu, knob 1..=16, unset;
}

const PACKED_KERNEL: &str = include_str!("packed_gpu.cu");
const FA2_BQ: usize = 64;
const FA2_BK: usize = 64;
const FA2_THREADS: usize = 128;
const FA2_MAX_DIM: usize = 128;

fn packed_hpad(width: usize) -> usize {
    match width {
        ..=16 => 16,
        17..=64 => 64,
        65..=80 => 80,
        _ => 128,
    }
}

fn packed_entry(width: usize, dense: bool) -> &'static str {
    match (dense, packed_hpad(width)) {
        (false, 16) => "fa2_packed_d16",
        (false, 64) => "fa2_packed_d64",
        (false, 80) => "fa2_packed_d80",
        (false, _) => "fa2_packed_d128",
        (true, 16) => "fa2_dense_d16",
        (true, 64) => "fa2_dense_d64",
        (true, 80) => "fa2_dense_d80",
        (true, _) => "fa2_dense_d128",
    }
}

tessera_device::device_module!(
    pub packed_cuda_source,
    packed_cuda_source_with = Cuda("packed.kernel", PACKED_KERNEL, crate::LOCAL)
);
tessera_device::device_module!(pub packed_rocm_source = Rocm("packed.kernel", PACKED_KERNEL, crate::LOCAL));

fn packed_source(
    rocm: bool,
    entry: &'static str,
    bound: Option<usize>,
    x_bf16: bool,
    y_bf16: bool,
) -> Source {
    let bound_key = if rocm {
        "FA2_PACKED_WAVES"
    } else {
        "FA2_PACKED_MIN_BLOCKS"
    };
    let defs = [
        bound.map(|v| (bound_key, v)),
        x_bf16.then_some(("FA2_X_BF16", 1)),
        y_bf16.then_some(("FA2_Y_BF16", 1)),
    ];
    let defs = defs.into_iter().flatten();
    if rocm {
        Source::rocm(cuda_prefixed(packed_rocm_source(), defs), entry)
    } else {
        packed_cuda_source_with(entry, defs)
    }
}

fn packed_cuda_cap(width: usize, arch: &str) -> usize {
    if width > 16 {
        return 1;
    }
    let max_threads = if matches!(arch, "sm_80" | "sm_90" | "sm_100") {
        2048
    } else {
        1536
    };
    5.min(max_threads / FA2_THREADS)
}

fn packed_bq(rocm: bool, width: usize) -> usize {
    match (rocm, packed_hpad(width)) {
        (true, 64 | 80 | 128) => 256,
        (false, 64 | 80 | 128) => 128,
        _ => FA2_BQ,
    }
}

fn packed_bk(rocm: bool, width: usize) -> usize {
    if rocm && packed_hpad(width) >= 80 {
        32
    } else {
        FA2_BK
    }
}

fn packed_threads(rocm: bool, width: usize) -> usize {
    match (rocm, packed_hpad(width)) {
        (true, 64 | 80 | 128) => 512,
        (false, 64 | 80 | 128) => 256,
        _ => FA2_THREADS,
    }
}

fn packed_smem(rocm: bool, width: usize, x_bf16: bool) -> usize {
    let hpad = packed_hpad(width);
    let bq = packed_bq(rocm, width);
    let warps = packed_threads(rocm, width) / 32;
    let bounds = (bq * 2 + warps * 2) * 4;
    if rocm {
        let bk = packed_bk(true, width);
        let bufs = if hpad >= 64 { 2 } else { 1 };
        (bufs * bk * (2 * hpad + 8) * 2).max(bounds)
    } else {
        let bufs = if x_bf16 && hpad <= 80 { 2 } else { 1 };
        bufs * 2 * FA2_BK * hpad * 2 + bounds + (warps * 4 + 4) * 4
    }
}

/// Native packed varlen FlashAttention-2 kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm { "flash_packed_rocm" } else { "flash_packed_cuda" },
    sizes = self.attn.sizes(),
    work = self.attn.seqs * self.attn.heads * self.attn.queries * self.attn.seen() * self.attn.width,
    accepts = packed_accepts,
    emits = packed_emits,
    needs = packed_needs(self),
    order = Order::PerConfig,
    source = packed_source(
        self.rocm,
        packed_entry(self.attn.width, self.dense),
        self.min_blocks,
        self.x_bf16,
        self.y_bf16,
    ),
    launches = packed_launches,
    load = packed_load,
    unproven,
)]
struct PackedAttend {
    attn: Attn,
    scale: f32,
    rocm: bool,
    dense: bool,
    min_blocks: Option<usize>,
    x_bf16: bool,
    y_bf16: bool,
    strides: [usize; 3],
    offs: [usize; 3],
}

fn packed_accepts(k: &PackedAttend, input: usize, form: &dyn Stored) -> bool {
    if !k.dense && input == 3 {
        form.name() == "u32"
    } else {
        crate::io_form(k.x_bf16, form)
    }
}

fn packed_emits(k: &PackedAttend, form: &dyn Stored) -> bool {
    crate::io_form(k.y_bf16, form)
}

fn packed_needs(k: &PackedAttend) -> Needs {
    let bf16 = !k.rocm && (k.x_bf16 || k.y_bf16);
    Needs {
        tile: k.rocm,
        fp16_tile: !k.rocm && !bf16,
        bf16_tile: bf16,
        ..needs(
            if k.rocm { Backend::Rocm } else { Backend::Cuda },
            packed_smem(k.rocm, k.attn.width, k.x_bf16),
            packed_threads(k.rocm, k.attn.width),
        )
    }
}

fn packed_load(k: &PackedAttend, len: usize) -> Option<Load> {
    let a = &k.attn;
    let total_rows = if k.dense {
        a.seqs * a.queries
    } else {
        a.queries
    };
    let bq = packed_bq(k.rocm, a.width);
    let threads = packed_threads(k.rocm, a.width);
    let blocks = total_rows.div_ceil(bq);
    let groups = blocks * a.heads;
    let seen = a.seen().max(1);
    let x_w = if k.x_bf16 { 2 } else { 4 };
    let y_w = if k.y_bf16 { 2 } else { 4 };
    let q_bytes = (x_w * len) as f64;
    let kv_bytes = (x_w * seen * a.kv_heads * a.width * blocks) as f64;
    let mut load = Load {
        threads: groups * threads,
        group: threads,
        trips: seen.div_ceil(packed_bk(k.rocm, a.width)) as f64,
        reads: vec![q_bytes, kv_bytes, kv_bytes],
        written: (y_w * len) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn packed_launches(k: &PackedAttend, step: &Step) -> Vec<Launch> {
    let a = &k.attn;
    let total_rows = if k.dense {
        a.seqs * a.queries
    } else {
        a.queries
    };
    let bq = packed_bq(k.rocm, a.width);
    let shape = Shape::Grid {
        across: a.heads,
        down: total_rows.div_ceil(bq),
        threads: packed_threads(k.rocm, a.width),
    };
    let mut args: Vec<Arg> = if k.dense {
        (0..3).map(|i| step.read(i)).collect()
    } else {
        (0..4).map(|i| step.read(i)).collect()
    };
    args.extend([step.out(), Arg::value(&k.scale), Arg::count(total_rows)]);
    if k.dense {
        args.push(Arg::count(a.queries));
    }
    args.extend([
        Arg::count(a.heads),
        Arg::count(a.kv_heads),
        Arg::count(a.width),
        Arg::count(usize::from(a.mask.causal())),
    ]);
    for i in 0..3 {
        args.push(Arg::count(k.strides[i]));
        args.push(Arg::count(k.offs[i]));
    }
    vec![Launch { args, shape }]
}

fn peel_row_slice(tree: &Tree, orig: T, rows: usize, row_w: usize) -> (T, usize, usize) {
    let form = tree.node(orig).form.name();
    let mut cur = orig;
    while !tree.root(cur) && matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_)))) {
        cur = tree.node(cur).args[0];
    }
    if !tree.root(cur)
        && let Term::Op(Op::View(View::Slice { axis, start, len })) = &tree.node(cur).term
    {
        let src = tree.node(cur).args[0];
        let sh = &tree.node(src).shape;
        let last = sh.last().copied().unwrap_or(0);
        if (*axis as usize) + 1 == sh.len()
            && tree.node(src).form.name() == form
            && tree.elements(src) == rows * last
            && last.is_multiple_of(8)
            && let Some(st) = tree.eval(start).and_then(|v| usize::try_from(v).ok())
            && let Some(ln) = tree.eval(len).and_then(|v| usize::try_from(v).ok())
            && ln == row_w
            && st.is_multiple_of(8)
            && st + row_w <= last
        {
            return (src, last, st);
        }
    }
    (orig, row_w, 0)
}

fn check_packed(tree: &Tree, at: T, rocm: bool) -> Option<Result<Vec<Draft>, String>> {
    let site: sites::Attend = tree.site(at)?;
    let a = site.sizes;
    let dense = match site.packed {
        Some(_) => false,
        None => {
            if site.rows.is_some()
                || !matches!(a.mask, Mask::Causal | Mask::Bidirectional)
                || a.keys != Extent::Fixed(a.queries)
                || a.seqs == 0
            {
                return None;
            }
            true
        }
    };
    let total_rows = if dense { a.seqs * a.queries } else { a.queries };
    let q_name = site.q_form.name();
    let x_bf16 = match (q_name, a.k_form.name(), a.v_form.name()) {
        ("f32", "f32", "f32") => false,
        ("bf16", "bf16", "bf16") => true,
        _ => return Some(Err("packed fa2 requires matching f32 or bf16 qkv".into())),
    };
    let y_bf16 = match a.out_form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return Some(Err("packed fa2 requires f32 or bf16 out".into())),
    };
    if a.width == 0 || a.width > FA2_MAX_DIM || !a.width.is_multiple_of(8) {
        return Some(Err(format!(
            "head width {} (requires 8..={FA2_MAX_DIM}, multiple of 8)",
            a.width
        )));
    }
    if total_rows == 0 || a.kv_heads == 0 || !a.heads.is_multiple_of(a.kv_heads) {
        return Some(Err("packed fa2 requires positive rows and valid gqa".into()));
    }
    let target = Target {
        rows: tree.size(DimName::Rows).unwrap_or(total_rows as u64),
        chip: &tree.chip,
    };
    let min_blocks = if rocm {
        RocmTune::at(&tree.knobs, target).waves_per_eu()
    } else {
        let cap = packed_cuda_cap(a.width, &tree.chip);
        CudaTune::at(&tree.knobs, target)
            .min_blocks()
            .map(|v| v.min(cap))
    };
    let qw = a.heads * a.width;
    let kvw = a.kv_heads * a.width;
    let (q, qs, qo) = peel_row_slice(tree, site.q, total_rows, qw);
    let (k, ks, ko) = peel_row_slice(tree, site.k, total_rows, kvw);
    let (v, vs, vo) = peel_row_slice(tree, site.v, total_rows, kvw);
    let kernel = PackedAttend {
        attn: a,
        scale: site.scale,
        rocm,
        dense,
        min_blocks,
        x_bf16,
        y_bf16,
        strides: [qs, ks, vs],
        offs: [qo, ko, vo],
    };
    let out_len = total_rows * a.heads * a.width;
    if let Some(bounds) = site.packed {
        Some(Ok(vec![Draft::new(kernel, [q, k, v, bounds], out_len)]))
    } else {
        Some(Ok(vec![Draft::new(kernel, [q, k, v], out_len)]))
    }
}

fn check_cuda(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_packed(tree, at, false)
}

fn check_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_packed(tree, at, true)
}

cuda_rule!("flash_packed_cuda", check = check_cuda);
rocm_rule!("flash_packed_rocm", check = check_rocm);
