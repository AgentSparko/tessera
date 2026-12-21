//! Native CUDA and ROCm ragged prefill attention.

use crate::decode::{
    RaggedMeta, decode_row_cap, decode_target, parse_ragged_all, rocm_bk, sunk_args,
};
use tessera_device::{Backend, cuda_prefixed, cuda_rule, needs, rocm_rule};
use tessera_graph::{Mask, Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const CUDA_KERNEL: &str = include_str!("sunk_cuda.cu");
const ROCM_KERNEL: &str = include_str!("sunk_rocm.cu");
const WARPS: usize = 4;
const BQ: usize = WARPS * 16;
const THREADS: usize = WARPS * 32;
const LISTED_MIN_ROWS: usize = 16;

fn cuda_bk(width: usize, fp8_mma: bool) -> usize {
    if width < 256 || fp8_mma { 64 } else { 16 }
}

tessera_lower::knob_table! {
    kernel "flash_sunk_cuda" as FlashTune;
    // Spread slots of a shared query block over extra blocks.
    spread = 1, knob 0..=1;
    fp8_min_blocks, knob 1..=3, unset;
    min_blocks, knob 1..=2, unset;
}

tessera_lower::knob_table! {
    kernel "flash_sunk_rocm" as RocmFlashTune;
    bk_256 = 32, knob 16..=32;
    waves_per_eu, knob 1..=2, unset;
}

tessera_device::device_module!(
    pub cuda_sunk_source,
    cuda_sunk_source_with = Cuda("sunk_cuda.kernel", CUDA_KERNEL, crate::LOCAL)
);
tessera_device::device_module!(pub rocm_sunk_source = Rocm("sunk_rocm.kernel", ROCM_KERNEL, crate::LOCAL));

fn fp8_min_blocks_cap(chip: &str) -> usize {
    if matches!(crate::sm_number(chip), Some(89) | Some(120..)) {
        3
    } else {
        2
    }
}

fn sunk_entry(
    cuda: bool,
    width: usize,
    kv_form: &str,
    fp8_mma: bool,
    has_rel: bool,
    x_bf16: bool,
    y_bf16: bool,
) -> Option<&'static str> {
    let io = x_bf16 || y_bf16;
    if !cuda {
        return match (has_rel, io) {
            (false, false) => dec_table!("rocm_flash_sunk_v2", "", width, kv_form),
            (true, false) => dec_table!("rocm_flash_sunk_v2", "_rel", width, kv_form),
            (_, true) => None,
        };
    }
    match (width, kv_form, fp8_mma, io) {
        (64, "bf16", _, _) => xy_entry!(suffix "cuda_flash_sunk_v2_64_bf16", x_bf16, y_bf16),
        (128, "bf16", _, _) => xy_entry!(suffix "cuda_flash_sunk_v2_128_bf16", x_bf16, y_bf16),
        (256, "bf16", _, _) => xy_entry!(suffix "cuda_flash_sunk_v2_256_bf16", x_bf16, y_bf16),
        (128, "nvfp4_g16", _, _) => {
            xy_entry!(suffix "cuda_flash_sunk_v2_128_nvfp4", x_bf16, y_bf16)
        }
        (128, "fp8", _, _) => xy_entry!(suffix "cuda_flash_sunk_v2_128_fp8", x_bf16, y_bf16),
        (256, "fp8", true, _) => xy_entry!(suffix "cuda_flash_sunk_v2_256_fp8", x_bf16, y_bf16),
        (256, "fp8", false, false) => Some("cuda_flash_sunk_v2_256_fp8_bf16"),
        (_, "int4_g32", _, _) | (_, _, _, true) => None,
        _ => dec_table!("cuda_flash_sunk_v2", "", width, kv_form),
    }
}

#[derive(Clone, Copy, Debug)]
struct SunkSpec {
    m: RaggedMeta,
    entry: &'static str,
    cuda: bool,
    fp8_mma: bool,
    /// Whether extra blocks take inner slot passes.
    spread: bool,
    min_blocks: Option<usize>,
    rocm_bk_256: usize,
}

impl SunkSpec {
    fn rocm_tile_bk(&self) -> usize {
        if self.m.width >= 256 {
            self.rocm_bk_256
        } else {
            rocm_bk(self.m.width, self.m.rdna4)
        }
    }
    /// Extra blocks per head, one per slot past the first.
    fn extra(&self) -> usize {
        if self.spread { self.m.segments - 1 } else { 0 }
    }

    /// Timing sizes, with CUDA's extra blocks plus one.
    fn sizes(&self) -> Vec<usize> {
        let m = &self.m;
        let mut out = vec![m.rows.most(), m.keys.most(), m.heads, m.width];
        if self.cuda {
            out.push(self.extra() + 1);
        }
        out
    }

    fn smem(&self) -> usize {
        let meta = (BQ * 4) * 4;
        if self.cuda {
            let has_rel = self.m.rel_win > 0;
            let bf16_bk = cuda_bk(self.m.width, false);
            let q_bf16 = if self.m.width >= 256 {
                WARPS * 12 * 32 * 16
            } else {
                0
            };
            let rel_bf16 = if has_rel { (BQ + bf16_bk) * 16 * 2 } else { 0 };
            let bf16_total = 2 * bf16_bk * self.m.width * 2 + q_bf16 + rel_bf16 + bf16_bk * 13;
            let fp8_bk = cuda_bk(self.m.width, true);
            let fp8_q_sk = if self.m.width >= 256 {
                1
            } else {
                self.m.width / 32
            };
            let rel_fp8 = if has_rel {
                WARPS * 32 * 16 + (BQ + fp8_bk) * 16 * 2
            } else {
                0
            };
            let fp8_total = 2 * fp8_bk * self.m.width
                + WARPS * fp8_q_sk * 32 * 16
                + BQ * 4
                + rel_fp8
                + fp8_bk * 13;
            let body = if self.m.width >= 256 {
                if self.fp8_mma { fp8_total } else { bf16_total }
            } else if self.m.kv_form.name() == "fp8" {
                bf16_total.max(fp8_total)
            } else {
                bf16_total
            };
            return body + meta + 176;
        }
        let bk = self.rocm_tile_bk();
        let q = BQ * self.m.width * 2;
        let kv_stage = (bk * self.m.width + self.m.width * bk) * 2;
        let rel_stage = if self.m.rel_win > 0 {
            let rel_lo = (bk * self.m.width * 2).max((WARPS * 16 * (16 + bk)) * 4);
            rel_lo + (BQ + bk) * 16 * 2
        } else {
            0
        };
        q + kv_stage.max(rel_stage).max(meta)
    }

    fn name(&self) -> &'static str {
        if self.cuda {
            "flash_sunk_cuda"
        } else {
            "flash_sunk_rocm"
        }
    }

    fn source(&self) -> Source {
        if self.cuda {
            let name = if self.m.kv_form.name() == "fp8" && self.m.width <= 128 {
                "CS_FP8_MIN_BLOCKS"
            } else {
                "CS_MIN_BLOCKS"
            };
            let defs = [
                self.min_blocks.map(|mb| (name, mb)),
                (self.m.rel_win == 0).then_some(("CS_NO_REL", 1)),
            ];
            cuda_sunk_source_with(self.entry, defs.into_iter().flatten())
        } else {
            let bias_def = self
                .m
                .bias_stride
                .is_some()
                .then_some(("ROCM_SLOT_BIAS", 1));
            let bk_def = (self.m.width >= 256).then_some(("ROCM_SUNK_BK_256", self.rocm_bk_256));
            let defs = [
                self.min_blocks.map(|w| ("ROCM_SUNK_WAVES", w)),
                bias_def,
                bk_def,
            ];
            Source::rocm(
                cuda_prefixed(rocm_sunk_source(), defs.into_iter().flatten()),
                self.entry,
            )
        }
    }
}

fn pf_emits(k: &FlashSunk, form: &dyn Stored) -> bool {
    crate::io_form(k.0.m.y_bf16, form)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0.name(),
    sizes = self.0.sizes(),
    work = self.0.m.rows.most() * self.0.m.heads * self.0.m.seen() * self.0.m.width,
    guess = if self.0.fp8_mma { GUESS * 0.24 } else { GUESS * 0.25 },
    accepts = self.0.m.accepts(input, form),
    emits = pf_emits,
    needs = pf_needs(&self.0),
    order = Order::PerConfig,
    source = self.0.source(),
    launches = pf_launches,
    load = pf_load,
    load_key = load_key((
        self.0.m.rows,
        self.0.m.keys,
        self.0.m.heads,
        self.0.m.kv_heads,
        self.0.m.width,
        self.0.m.window,
        self.0.m.kv_form.name(),
        self.0.cuda,
        self.0.fp8_mma,
        self.0.m.rel_win > 0,
        self.0.m.x_bf16,
        (
            self.0.m.y_bf16,
            self.0.m.picks,
            self.0.m.rdna4,
            self.0.extra(),
            self.0.min_blocks,
            self.0.m.bias_stride.is_some(),
            self.0.rocm_bk_256,
        ),
    )),
)]
struct FlashSunk(SunkSpec);

fn pf_needs(s: &SunkSpec) -> Needs {
    let backend = if s.cuda { Backend::Cuda } else { Backend::Rocm };
    Needs {
        tile: !s.cuda,
        fp16_tile: s.cuda,
        mxfp8_tile: s.cuda && s.fp8_mma,
        ..needs(backend, s.smem(), THREADS)
    }
}

fn pf_load(k: &FlashSunk, len: usize) -> Option<Load> {
    let m = &k.0.m;
    let rows = m.rows.most().max(1);
    let blocks = rows.div_ceil(BQ);
    let groups = blocks * m.heads;
    let seen = m.seen();
    let bk = if k.0.cuda {
        cuda_bk(m.width, k.0.fp8_mma)
    } else {
        k.0.rocm_tile_bk()
    };
    let q_elem = if m.x_bf16 { 2 } else { 4 };
    let y_elem = if m.y_bf16 { 2 } else { 4 };
    let q_bytes = (q_elem * len) as f64;
    let kv_bytes = (m.kv_form.bytes(seen * m.kv_heads * m.width) * blocks) as f64;
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: seen.div_ceil(bk) as f64,
        reads: vec![q_bytes, kv_bytes, kv_bytes],
        written: (y_elem * len) as f64,
        flight: 1024.0,
        group_bytes: k.0.smem() as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    if k.0.cuda && m.width >= 256 {
        let qk_pv_ops = (4 * BQ * bk * m.width) as f64 / THREADS as f64;
        if k.0.fp8_mma {
            load.trip.fp8_flops = qk_pv_ops;
        } else {
            load.trip.bf16_flops = qk_pv_ops;
            if m.kv_form.name() == "fp8" {
                load.trip.e4m3 = (2 * bk * m.width / THREADS) as f64;
            }
        }
    }
    Some(load)
}

fn pf_launches(k: &FlashSunk, step: &Step) -> Vec<Launch> {
    let m = &k.0.m;
    let mut args = sunk_args(m, step, None, m.sink_mode);
    args.extend([step.read(8), m.bias_stride.map_or(Arg::count(0), Arg::size)]);
    if k.0.cuda {
        args.push(Arg::count(k.0.extra()));
    }
    let shape = Shape::Grid {
        across: (m.rows.most().div_ceil(BQ) + k.0.extra()) * m.heads,
        down: 1,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

/// Whether `reads[6]` is a matching ragged QSA op.
pub(crate) fn qsa_unique_ids(tree: &Tree, reads: &[T; 8]) -> bool {
    let qsa_node = tree.node(reads[6]);
    let Term::Op(Op::Qsa(qsa_op)) = qsa_node.term else {
        return false;
    };
    qsa_op.ragged
        && qsa_node.args.len() >= 5
        && qsa_node.args[3] == reads[3]
        && qsa_node.args[4] == reads[4]
}

/// Whether QSA picks cover all causal keys densely.
pub(crate) fn qsa_dense_ok(tree: &Tree, at: T, m: &RaggedMeta, reads: &[T; 8]) -> bool {
    if m.picks == 0 || m.rel_win > 0 || !qsa_unique_ids(tree, reads) {
        return false;
    }
    let Term::Op(Op::Attend(a)) = &tree.node(at).term else {
        return false;
    };
    if a.tree || a.slot_bias || !matches!(a.mask, Mask::Causal | Mask::Back(_)) {
        return false;
    }
    let qsa_node = tree.node(reads[6]);
    let Term::Op(Op::Qsa(qsa_op)) = qsa_node.term else {
        return false;
    };
    let &[qsa_seqs, qsa_most, _] = &tree.node(qsa_node.args[1]).shape[..] else {
        return false;
    };
    let &[seqs, _, _, _] = &tree.node(reads[1]).shape[..] else {
        return false;
    };
    if qsa_seqs < seqs {
        return false;
    }
    let compress = qsa_op.compress as usize;
    let budget = qsa_op.budget as usize;
    let att_keys = m.keys.most();
    if compress == 0 || att_keys == 0 {
        return false;
    }
    let block_topk = budget / compress;
    block_topk > 0
        && att_keys <= qsa_most
        && att_keys <= m.picks
        && att_keys / compress <= block_topk
        && qsa_most / compress <= block_topk
}

fn check_sunk_for(
    tree: &Tree,
    at: T,
    cuda: bool,
    fallback: bool,
) -> Option<Result<Vec<Draft>, String>> {
    let allow_bf16 = cuda && !fallback;
    let (m, reads) = match parse_ragged_all(tree, at, allow_bf16, !cuda, true)? {
        Ok(ok) => ok,
        Err(e) => return Some(Err(e)),
    };
    let wide_fp8 = m.width == 256 && m.kv_form.name() == "fp8";
    if fallback && !wide_fp8 {
        return None;
    }
    let fp8_mma = allow_bf16 && wide_fp8;
    let [r0, r1, r2, r3, r4, r5, r6, r7, _] = reads;
    if m.picks > 0 && !qsa_dense_ok(tree, at, &m, &[r0, r1, r2, r3, r4, r5, r6, r7]) {
        return None;
    }
    let bf16_compute = tree.compute_at(at) == Compute::Bf16;
    if cuda && m.width == 256 && !bf16_compute {
        return Some(Err("cuda D=256 requires bf16 compute".into()));
    }
    let rows_n = m.rows.most();
    let min_rows = if m.picks > 0 {
        match tree
            .knobs
            .lookup_at("listed_gqa_rocm", "min_rows", &decode_target(tree, rows_n))
        {
            Some(v) => v,
            None => LISTED_MIN_ROWS,
        }
    } else {
        decode_row_cap(tree, &m, cuda, bf16_compute)
    };
    if rows_n < min_rows {
        return Some(Err(format!("rows {rows_n} below {min_rows}")));
    }
    let Some(entry) = sunk_entry(
        cuda,
        m.width,
        m.kv_form.name(),
        fp8_mma,
        m.rel_win > 0,
        m.x_bf16,
        m.y_bf16,
    ) else {
        return Some(Err(format!(
            "unsupported width {} or kv form {}",
            m.width,
            m.kv_form.name()
        )));
    };
    let target = decode_target(tree, rows_n);
    let (spread, min_blocks, rocm_bk_256) = if cuda {
        let tune = FlashTune::at(&tree.knobs, target);
        let mb = if m.kv_form.name() == "fp8" && m.width <= 128 {
            tune.fp8_min_blocks()
                .map(|v| v.min(fp8_min_blocks_cap(&tree.chip)))
        } else {
            tune.min_blocks()
        };
        (tune.spread() > 0, mb, 16)
    } else {
        let rt = RocmFlashTune::at(&tree.knobs, target);
        let bk = if rt.bk_256() >= 32 { 32 } else { 16 };
        (false, rt.waves_per_eu(), bk)
    };
    let spec = SunkSpec {
        m,
        entry,
        cuda,
        fp8_mma,
        spread,
        min_blocks,
        rocm_bk_256,
    };
    Some(Ok(vec![Draft::new(
        FlashSunk(spec),
        reads,
        rows_n * m.heads * m.width,
    )]))
}

fn check_sunk_cuda(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_sunk_for(tree, at, true, false)
}

fn check_sunk_cuda_fallback(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_sunk_for(tree, at, true, true)
}

fn check_sunk_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_sunk_for(tree, at, false, false)
}

cuda_rule!("flash_sunk_cuda", check = check_sunk_cuda);
cuda_rule!("flash_sunk_cuda_fallback", check = check_sunk_cuda_fallback);
rocm_rule!("flash_sunk_rocm", check = check_sunk_rocm);
