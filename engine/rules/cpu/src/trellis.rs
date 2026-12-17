//! Fused CPU A8 INT8 GEMM for dense `pmul1x-f16` trellis weights.

use tessera_codegen::prelude::*;
use tessera_linear::Dense;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Read, Shape, Source, Step, T, Tree, ZoneKind,
};

/// Superblock width for `pmul1x-f16` trellis matrices.
const BLOCK: usize = 128;

/// Packed `f32` words for one decoded superblock panel and bias.
const DECODED_SB_WORDS: usize = BLOCK * BLOCK / 4 + BLOCK;

/// Codebook id for `pmul1x-f16` in `tessera_mem::trellis`.
const PMUL1X_F16_BOOK: u32 = 3;

tessera_kernel_registry::knob_table! {
    kernel "cpu_trellis_a8";
    target_groups = 0, knob 0..=256;
    min_chunk = 32, knob 2..=128;
    max_chunk = 256, knob 8..=8192;
    decode_kib = 8192, knob 0..=65536;
}

/// Native CPU entry for fused A8 prep, decode, and GEMM.
#[kernel]
fn cpu_trellis_a8(
    x: Buf<F32>,
    #[form(form)] w: Buf<Dyn>,
    suh: Buf<F32>,
    svh: Buf<F32>,
    prep: BufMut<F32>,
    out: BufMut<F32>,
    phase: u32,
    m: u32,
    n: u32,
    k: u32,
    tile: u32,
    k4: u32,
    turned: u32,
    #[build] form: &'static dyn Stored,
) {
    if gid()
        >= phase
            + m * n * k
            + tile
            + k4
            + turned
            + (x[0] + w[0] + suh[0] + svh[0] + prep[0] + out[0]) as u32
    {
        return;
    }
}

/// Fused `pmul1x-f16` prep, decode, A8 INT8 GEMM, and output rotation.
#[derive(Clone, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_trellis_a8",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS / 16.0,
    runs_on = ZoneKind::Cpu,
    accepts = accepts(self, input, form),
    source = Source::named(cpu_trellis_a8_ir(self.form), "cpu_trellis_a8"),
    launches = launches,
)]
struct TrellisA8 {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub k4: usize,
    pub turned: bool,
    pub target_groups: usize,
    pub min_chunk: usize,
    pub max_chunk: usize,
    pub decode_kib: usize,
    pub form: &'static dyn Stored,
}

fn accepts(g: &TrellisA8, input: usize, form: &dyn Stored) -> bool {
    if input == 1 {
        form.name() == g.form.name()
    } else {
        form.name() == "f32"
    }
}

/// Computes `(chunks, chunk_rows)` with even `chunk_rows` when split.
fn plan_chunks(
    m: usize,
    n: usize,
    target_groups: usize,
    min_chunk: usize,
    max_chunk: usize,
) -> (usize, usize) {
    let n_blocks = (n / BLOCK).max(1);
    let target = if target_groups == 0 {
        crate::host_threads() * 4
    } else {
        target_groups
    };
    let min_c = min_chunk.max(2).next_multiple_of(2);
    let max_c = max_chunk.max(min_c).next_multiple_of(2);
    // Single row strip when columns already saturate threads.
    if n_blocks >= target {
        return (1, m.max(1));
    }
    let want_chunks = target.div_ceil(n_blocks).max(1);
    let min_chunks = m.div_ceil(max_c);
    let max_chunks = m.div_ceil(min_c).max(min_chunks);
    let chunks = want_chunks.clamp(min_chunks, max_chunks).max(1);
    if chunks == 1 {
        return (1, m.max(1));
    }
    let chunk = m.div_ceil(chunks).next_multiple_of(2);
    (m.div_ceil(chunk), chunk)
}

/// Whether superblocks should predecode once into scratch.
fn use_predecode(chunks: usize, n: usize, k: usize, decode_kib: usize) -> bool {
    if chunks < 4 || decode_kib == 0 {
        return false;
    }
    let blocks = (n / BLOCK) * (k / BLOCK);
    blocks * DECODED_SB_WORDS * 4 <= decode_kib * 1024
}

fn launches(g: &TrellisA8, step: &Step) -> Vec<Launch> {
    let suh = if g.turned { step.read(2) } else { step.read(0) };
    let svh = if g.turned { step.read(3) } else { step.read(0) };
    let bufs = [
        step.read(0),
        step.read(1),
        suh,
        svh,
        step.out_at(1),
        step.out(),
    ];
    let make_args = |phase: usize, tile: usize| -> Vec<Arg> {
        let mut args = bufs.to_vec();
        args.extend([
            Arg::count(phase),
            Arg::count(g.m),
            Arg::count(g.n),
            Arg::count(g.k),
            Arg::count(tile),
            Arg::count(g.k4),
            Arg::count(usize::from(g.turned)),
        ]);
        args
    };
    let prep_strip = if g.m * g.k < 65536 {
        g.m.next_multiple_of(2).max(2)
    } else {
        g.m.div_ceil(crate::host_threads() * 2)
            .clamp(2, 32)
            .next_multiple_of(2)
    };
    let prep_groups = g.m.div_ceil(prep_strip);
    let n_blocks = g.n / BLOCK;
    let kb_cnt = g.k / BLOCK;
    let (chunks, chunk) = plan_chunks(g.m, g.n, g.target_groups, g.min_chunk, g.max_chunk);
    let predecode = use_predecode(chunks, g.n, g.k, g.decode_kib);
    let (p0, p1, p0_groups) = if predecode {
        (2, 3, prep_groups + n_blocks * kb_cnt)
    } else {
        (0, 1, prep_groups)
    };
    vec![
        Launch {
            args: make_args(p0, prep_strip),
            shape: Shape::Grid {
                across: p0_groups,
                down: 1,
                threads: 1,
            },
        },
        Launch {
            args: make_args(p1, chunk),
            shape: Shape::Grid {
                across: chunks * n_blocks,
                down: 1,
                threads: 1,
            },
        },
    ]
}

/// Packed `f32` words needed by prep and optional predecoded weights.
fn scratch_words(m: usize, n: usize, k: usize, predecode: bool) -> usize {
    let base = m.next_multiple_of(2) * (k / 4) + m * (k / BLOCK);
    if predecode {
        base.next_multiple_of(16) + (n / BLOCK) * (k / BLOCK) * DECODED_SB_WORDS
    } else {
        base
    }
}

/// Fused rotated or unrotated `pmul1x-f16` trellis matmul on CPU.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let d = Dense::find_half(tree, at, BLOCK, false)?.ok()?;
    if d.book != PMUL1X_F16_BOOK {
        return None;
    }
    let tune = Tune::at(&tree.knobs, tessera_linear::plan_target(tree, d.m));
    let mut reads = vec![Read::Node(d.x), Read::Node(d.w)];
    if let Some([suh, svh]) = d.turn {
        reads.push(Read::Node(suh));
        reads.push(Read::Node(svh));
    }
    let (chunks, _) = plan_chunks(
        d.m,
        d.n,
        tune.target_groups(),
        tune.min_chunk(),
        tune.max_chunk(),
    );
    let predecode = use_predecode(chunks, d.n, d.k, tune.decode_kib());
    let kernel = TrellisA8 {
        m: d.m,
        n: d.n,
        k: d.k,
        k4: (d.k2 * 2) as usize,
        turned: d.turned(),
        target_groups: tune.target_groups(),
        min_chunk: tune.min_chunk(),
        max_chunk: tune.max_chunk(),
        decode_kib: tune.decode_kib(),
        form: d.form,
    };
    let draft =
        Draft::new(kernel, reads, d.m * d.n).scratch(scratch_words(d.m, d.n, d.k, predecode));
    Some(vec![draft])
}

tessera_lower::rule!("cpu_trellis_a8", propose);
