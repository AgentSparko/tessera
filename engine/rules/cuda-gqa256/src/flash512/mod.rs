//! CUDA split-D tensor-core ragged flash prefill for D=512.

use super::LOCAL;
use super::gqa512::{WIDTH, attention_args, geometry, page_pool};
use tessera_cuda_attention::{io_match, plain_io};
use tessera_device::{Backend, cuda_prefixed, cuda_rule, io_defs, needs};
use tessera_graph::{DimName, Order};
use tessera_lower::form::{F32_FORM, Load as Stored, kv_read};
use tessera_lower::kept::Layout;
use tessera_lower::{
    ByBackend, Compute, Draft, Extent, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape,
    Source, Step, T, Tree, load_key, plan_target,
};

const BQ: usize = 32;
const THREADS: usize = 256;
const BF16_BK: usize = 16;
const FP8_BK: usize = 32;
const BF16_SMEM: usize = 41_984;
const FP8_SMEM: usize = 50_176;

const PREFILL_SOURCE: &str = include_str!("prefill.cu");

tessera_device::device_module!(flash512_source = Cuda("flash512.cu", PREFILL_SOURCE, LOCAL));

tessera_lower::knob_table! {
    kernel "fast_flash512_cuda" as Flash512Tune;
    min_rows = 16, knob 1..=128;
    min_blocks, knob 1..=2, unset;
    fp8_min_blocks, knob 1..=2, unset;
}

fn f512_entry(kv: &str, fp8_mma: bool, x_bf16: bool, y_bf16: bool) -> Option<&'static str> {
    let base = match (kv, fp8_mma) {
        ("f32", false) => "tessera_flash512_f32",
        ("bf16", false) => "tessera_flash512_bf16",
        ("fp8", true) => "tessera_flash512_fp8",
        ("fp8", false) => "tessera_flash512_fp8_bf16",
        ("nvfp4_g16", false) => "tessera_flash512_nvfp4",
        _ => return None,
    };
    let prefix = match (x_bf16, y_bf16) {
        (false, false) => return Some(base),
        (true, false) => "bf16x_",
        (false, true) => "bf16y_",
        (true, true) => "bf16xy_",
    };
    Some(tessera_lower::prefixed(prefix, base))
}

/// Split-D tensor-core ragged prefill kernel for D=512.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_flash512_cuda",
    sizes = [self.rows.most(), self.keys.most(), self.heads, self.kv_heads, usize::from(self.fp8_mma)],
    work = self.rows.most() * self.heads * self.seen() * WIDTH,
    guess = GUESS * 0.5,
    accepts = pf_accepts,
    emits = pf_emits,
    needs = pf_needs(self),
    order = Order::PerConfig,
    source = pf_source(self),
    launches = pf_launches,
    load = pf_load,
    load_key = load_key(((self.rows, self.keys, self.heads, self.kv_heads, self.context), (self.kept.name(), self.is_index, self.sink_mode, self.scale.to_bits(), self.window), (self.fp8_mma, self.min_blocks, self.x_bf16, self.y_bf16, self.kv_form.name(), self.entry))),
)]
struct Flash512 {
    rows: Extent,
    keys: Extent,
    context: usize,
    heads: usize,
    kv_heads: usize,
    kept: &'static dyn Layout,
    is_index: bool,
    sink_mode: usize,
    scale: f32,
    window: (usize, usize),
    fp8_mma: bool,
    min_blocks: Option<u32>,
    x_bf16: bool,
    y_bf16: bool,
    kv_form: &'static dyn Stored,
    entry: &'static str,
}

impl Flash512 {
    fn seen(&self) -> usize {
        let span = self
            .window
            .0
            .saturating_add(self.window.1)
            .saturating_add(1);
        self.keys.most().min(span).max(1)
    }

    fn smem(&self) -> usize {
        if self.fp8_mma { FP8_SMEM } else { BF16_SMEM }
    }

    fn bk(&self) -> usize {
        if self.fp8_mma { FP8_BK } else { BF16_BK }
    }
}

fn pf_accepts(k: &Flash512, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.x_bf16, form),
        1 | 2 => form.name() == k.kv_form.name(),
        3 | 4 => form.name() == "u32",
        5 => k.sink_mode == 0 || form.name() == F32_FORM.name(),
        _ => false,
    }
}

fn pf_emits(k: &Flash512, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn pf_needs(k: &Flash512) -> Needs {
    Needs {
        dynamic_shared: k.smem(),
        bf16_tile: true,
        mxfp8_tile: k.fp8_mma,
        ..needs(Backend::Cuda, 0, THREADS)
    }
}

fn pf_source(k: &Flash512) -> Source {
    let def_name = if k.fp8_mma {
        "F512_FP8_MIN_BLOCKS"
    } else {
        "F512_MIN_BLOCKS"
    };
    let defs: Vec<(&'static str, usize)> = k
        .min_blocks
        .map(|v| (def_name, v as usize))
        .into_iter()
        .collect();
    let text = cuda_prefixed(flash512_source(), io_defs(defs, k.x_bf16, k.y_bf16, false));
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry: k.entry,
    }
}

fn pf_load(k: &Flash512, len: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let blocks = rows.div_ceil(BQ);
    let groups = blocks * k.heads;
    let seen = k.seen();
    let bk = k.bk();
    let q_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let q_bytes = (q_elem * len) as f64;
    let kv_bytes = (k.kv_form.bytes(seen * k.kv_heads * WIDTH) * blocks) as f64;
    let flops = (4 * BQ * bk * WIDTH) as f64 / THREADS as f64;
    let mut trip = Ops {
        fresh: 1.0,
        special: (BQ * bk) as f64 / THREADS as f64,
        float: (3 * BQ * bk) as f64 / THREADS as f64,
        ..Ops::default()
    };
    if k.fp8_mma {
        trip.fp8_flops = flops;
    } else {
        trip.bf16_flops = flops;
        if k.kv_form.name() == "fp8" {
            trip.e4m3 = (2 * bk * WIDTH / THREADS) as f64;
        }
    }
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: seen.div_ceil(bk).max(1) as f64,
        trip,
        reads: vec![q_bytes, kv_bytes, kv_bytes],
        written: (y_elem * len) as f64,
        flight: 1024.0,
        group_bytes: k.smem() as f64,
    })
}

fn pf_launches(k: &Flash512, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: attention_args!(k, step, k.sink_mode),
        shape: Shape::Grid {
            across: k.rows.most().div_ceil(BQ),
            down: k.heads,
            threads: THREADS,
        },
    }]
}

fn f512_check(tree: &Tree, at: T, fallback: bool) -> Option<Result<Vec<Draft>, String>> {
    let (a, span, most, kv_heads) = geometry(tree, at)?;
    let node = tree.node(at);
    let (q, k, v) = (node.args[0], node.args[1], node.args[2]);
    if tree.compute_at(at) != Compute::Bf16 {
        return Some(Err("flash512 requires bf16 compute".into()));
    }
    let kv_form = kv_read(tree.node(k).form);
    let v_form = kv_read(tree.node(v).form);
    if kv_form.name() != v_form.name() {
        return Some(Err(format!(
            "key form {} and value form {} differ",
            kv_form.name(),
            v_form.name()
        )));
    }
    let is_fp8 = kv_form.name() == "fp8";
    if fallback && !is_fp8 {
        return None;
    }
    let tune = Flash512Tune::at(&tree.knobs, plan_target(tree, span.rows));
    let min_rows = tune.min_rows().max(1);
    if span.rows < min_rows {
        return Some(Err(format!("rows {} below min_rows {min_rows}", span.rows)));
    }
    let (q_form, y_form) = (tree.node(q).form, node.form);
    if !plain_io(q_form) || !plain_io(y_form) {
        return Some(Err("flash512 query and output require f32 or bf16".into()));
    }
    let (sinks, sink_mode) = match a.sinks_arg() {
        Some(si) => {
            let s = node.args[si];
            if tree.node(s).form.name() != F32_FORM.name() {
                return Some(Err("flash512 sinks require f32".into()));
            }
            (s, 1 + usize::from(tree.node(s).shape.len() > 1))
        }
        None => (q, 0),
    };
    let mla_covered = k == v
        && kv_heads == 1
        && sink_mode <= 1
        && matches!(kv_form.name(), "fp8" | "bf16" | "f32");
    if mla_covered {
        let segments = tree
            .size(DimName::Segments)
            .map_or(1, |n| n as usize)
            .clamp(1, span.rows);
        let slot_rows = span.rows.div_ceil(segments);
        if slot_rows < min_rows {
            return Some(Err(format!(
                "slot_rows {slot_rows} below min_rows {min_rows}"
            )));
        }
    }
    let is_index = match page_pool(tree, k, v) {
        Ok(index) => index,
        Err(e) => return Some(Err(e)),
    };
    let (before, after) = a.mask.window(most);
    let window = (before.min(u32::MAX as usize), after.min(u32::MAX as usize));
    let Some(lists) = span.rows.checked_mul(span.heads) else {
        return Some(Err("flash512 output lists overflow".into()));
    };
    let u32_max = u32::MAX as usize;
    if lists > u32_max || span.keys.most() > u32_max || span.context > u32_max {
        return Some(Err("flash512 geometry exceeds u32 launch bounds".into()));
    }
    let fp8_mma = is_fp8 && !fallback;
    let (x_bf16, y_bf16) = (q_form.name() == "bf16", y_form.name() == "bf16");
    let Some(entry) = f512_entry(kv_form.name(), fp8_mma, x_bf16, y_bf16) else {
        return Some(Err(format!(
            "flash512 kv form {} (supports f32, bf16, fp8, nvfp4_g16)",
            kv_form.name()
        )));
    };
    let min_blocks = if fp8_mma {
        tune.fp8_min_blocks()
    } else {
        tune.min_blocks()
    };
    let kernel = Flash512 {
        rows: tree.node(q).extents[0],
        keys: span.keys,
        context: span.context,
        heads: span.heads,
        kv_heads,
        kept: span.kept,
        is_index,
        sink_mode,
        scale: a.scale,
        window,
        fp8_mma,
        min_blocks: min_blocks.map(|v| v as u32),
        x_bf16,
        y_bf16,
        kv_form,
        entry,
    };
    let reads = [
        Read::Node(q),
        Read::Node(k),
        Read::Node(v),
        Read::Node(span.slots),
        Read::Node(span.positions),
        Read::Node(sinks),
    ];
    Some(Ok(vec![Draft::new(kernel, reads, lists * WIDTH)]))
}

fn check_main(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    f512_check(tree, at, false)
}

fn check_fallback(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    f512_check(tree, at, true)
}

cuda_rule!("fast_flash512_cuda", check = check_main);
cuda_rule!("fast_flash512_cuda_fallback", check = check_fallback);
