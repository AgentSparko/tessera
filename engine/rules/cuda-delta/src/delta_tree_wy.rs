//! Linear/chunked WY GDN rule: BF16 QK MMA, F32 state.

use crate::kit::{
    Backend, cuda_rule, delta_args, kernel_file, needs, plan_target, ssm_io_load, ssm_to_delta,
};
use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Read, Shape,
    Step, T, Tree, load_key, sites,
};

const TWY_THREADS_DEF: usize = 128;
const TWY_VTILE: usize = 16;
const SSD_VTILE: usize = 32;
const TWY_SMEM_BYTES: usize = 32_768;
const TWY_COMMIT_SMEM_BYTES: usize = 21_168;
const TWY_VD_SMEM_BYTES: usize = 49_152;
const TWY_VD_COMMIT_SMEM_BYTES: usize = 37_552;
const SSD_SMEM_BYTES: usize = 29_360;
const DEC_FAST_MAX_ROWS: usize = 16;
const MIN_ROWS_DEF: usize = 4;
const SSM_MIN_ROWS_DEF: usize = 17;
const MIN_SLOT_ROWS_DEF: usize = 4;

/// Upper dimension caps preventing u32 index wraparound.
pub(crate) const MAX_ROWS: usize = 1 << 20;
pub(crate) const MAX_WIDTH: usize = 1 << 20;

tessera_lower::knob_table! {
    kernel "cuda_delta_tree_wy";
    min_rows = MIN_ROWS_DEF, knob 2..=64;
    min_slot_rows = MIN_SLOT_ROWS_DEF, knob 0..=64;
    max_rows = 0, knob 0..=65536;
    vd_prefer = 0, knob 0..=1;
}

tessera_lower::knob_table! {
    kernel "cuda_ssm_tree_wy" as SsmWyTune;
    min_rows = SSM_MIN_ROWS_DEF, knob 2..=64;
    min_slot_rows = MIN_SLOT_ROWS_DEF, knob 0..=64;
    max_rows = 0, knob 0..=65536;
}

kernel_file! {
    kernel = "delta_tree_wy",
    file = "delta_tree_wy.cu",
    rule = "cuda_delta_tree_wy",
    check = propose_tree_wy,
    concrete {
        twy_threads: TWY_THREADS = 128;
        twy_groups: TWY_GROUPS = 3, knob 1..=3;
        twy_commit_groups: TWY_COMMIT_GROUPS = 4, knob 1..=4;
        twy_wide: TWY_WIDE = 0, knob 0..=1;
    }
    entries {
        twy_wide = 1, chip "sm_121";
    }
}

/// Encodes plain float forms: 0=f32, 1=bf16, 2=f16.
fn form_code(form: &dyn Stored) -> Option<u32> {
    ["f32", "bf16", "f16"]
        .iter()
        .position(|&n| n == form.name())
        .map(|i| i as u32)
}

fn slot_matches(io_mask: u32, slot: usize, form: &dyn Stored) -> bool {
    form_code(form) == Some((io_mask >> (slot * 2)) & 3)
}

/// Validates dimension bounds against u32 wraparound.
pub(crate) fn check_twy_bounds(
    seqs: usize,
    [heads, kv_heads, key_width, width]: [usize; 4],
    rows: usize,
    [min_rows, max_rows]: [usize; 2],
) -> Option<()> {
    if key_width != 128
        || seqs == 0
        || heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || width == 0
        || width > MAX_WIDTH
        || !width.is_multiple_of(8)
        || rows < min_rows
        || rows > MAX_ROWS
        || (max_rows != 0 && rows > max_rows)
    {
        return None;
    }
    Some(())
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.erase { "cuda_delta_tree_wy" } else { "cuda_ssm_tree_wy" },
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * if self.erase { 4 } else { 3 },
    guess = twy_guess(self),
    accepts = twy_accepts,
    emits = twy_emits,
    needs = Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, twy_smem(self), TWY_THREADS_DEF)
    },
    order = Order::PerConfig,
    source = PORT.source(self.tune, twy_entry(self)),
    launches = twy_launches,
    commit = twy_commit,
    load = twy_load,
    load_key = twy_load_key(self),
    no_spare,
)]
struct CudaDeltaTreeWy {
    site: sites::Delta,
    keeping: Keeping,
    io_mask: u32,
    blocks: usize,
    preferred: bool,
    vd_prefer: bool,
    tune: base::Tune,
    erase: bool,
}

fn twy_guess(k: &CudaDeltaTreeWy) -> f64 {
    if k.erase && k.site.vector_decay && !k.vd_prefer {
        GUESS * 0.5
    } else if k.preferred {
        GUESS * 0.125
    } else {
        GUESS * 0.25
    }
}

fn twy_smem(k: &CudaDeltaTreeWy) -> usize {
    match (k.erase, k.site.vector_decay, k.keeping == Keeping::Commits) {
        (false, _, _) => SSD_SMEM_BYTES,
        (true, false, true) => TWY_COMMIT_SMEM_BYTES,
        (true, false, false) => TWY_SMEM_BYTES,
        (true, true, true) => TWY_VD_COMMIT_SMEM_BYTES,
        (true, true, false) => TWY_VD_SMEM_BYTES,
    }
}
fn twy_entry(k: &CudaDeltaTreeWy) -> &'static str {
    match (k.erase, k.site.vector_decay, k.keeping == Keeping::Commits) {
        (false, _, _) => "cuda_ssm_ssd_128",
        (true, false, true) => "cuda_delta_tree_wy_128_commit",
        (true, false, false) => "cuda_delta_tree_wy_128",
        (true, true, true) => "cuda_delta_tree_wy_128_vd_commit",
        (true, true, false) => "cuda_delta_tree_wy_128_vd",
    }
}

fn twy_load_key(k: &CudaDeltaTreeWy) -> u64 {
    let d = &k.site;
    let shape = (k.erase, d.vector_decay, k.vd_prefer, d.seqs, d.rows);
    let tail = (d.heads, d.kv_heads, d.width);
    let io = (k.keeping as u8, k.io_mask, k.tune);
    load_key((shape, tail, io))
}

fn twy_load(k: &CudaDeltaTreeWy, _: usize) -> Option<Load> {
    if k.erase && (!k.site.vector_decay || !k.vd_prefer) {
        return None;
    }
    let d = &k.site;
    let narrow = (0..6u8).fold(0u8, |m, i| {
        m | (u8::from(((k.io_mask >> (i * 2)) & 3) != 0) << i)
    });
    if !k.erase {
        let (rows, active, reads, written) = ssm_io_load(d, k.keeping, narrow);
        return Some(Load {
            threads: active * d.heads * d.width.div_ceil(SSD_VTILE) * TWY_THREADS_DEF,
            group: TWY_THREADS_DEF,
            trips: rows.div_ceil(32) as f64,
            trip: Ops {
                bf16_flops: 6_656.0,
                float: 48.0,
                special: 32.0 / TWY_THREADS_DEF as f64,
                held: 136.0,
                ..Ops::default()
            },
            reads,
            written,
            flight: 64.0,
            group_bytes: SSD_SMEM_BYTES as f64,
        });
    }
    let b = |i: u8| if (narrow & (1u8 << i)) != 0 { 2 } else { 4 };
    let (commit, store) = (k.keeping == Keeping::Commits, k.keeping != Keeping::Peeks);
    let rows = d.rows.most().max(1);
    let active = d.seqs.min(rows);
    let vtile = if k.tune.twy_wide() != 0 {
        SSD_VTILE
    } else {
        TWY_VTILE
    };
    let state = (active * d.heads * d.key_width * d.width * 4) as f64;
    let qk = d.kv_heads * d.key_width * (if commit { 0 } else { b(0) } + b(1));
    let vdb = d.heads * (d.width * b(2) + d.key_width * b(3) + b(4));
    let out = if commit {
        0.0
    } else {
        (rows * d.heads * d.width * b(5)) as f64
    };
    Some(Load {
        threads: active * d.heads * d.width.div_ceil(vtile) * TWY_THREADS_DEF,
        group: TWY_THREADS_DEF,
        trips: (rows.div_ceil(active.max(1)).div_ceil(16)) as f64,
        trip: Ops {
            bf16_flops: (vtile * 128 + 512) as f64,
            float: 64.0,
            special: 16.0,
            held: 128.0,
            ..Ops::default()
        },
        reads: vec![state + (rows * (qk + vdb)) as f64],
        written: if store { state } else { 0.0 } + out,
        flight: 64.0,
        group_bytes: twy_smem(k) as f64,
    })
}

fn twy_accepts(k: &CudaDeltaTreeWy, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => slot_matches(k.io_mask, input, form),
        5 | 6 => form.name() == "u32",
        7 => form.name() == "f32",
        _ => false,
    }
}

fn twy_emits(k: &CudaDeltaTreeWy, form: &dyn Stored) -> bool {
    slot_matches(k.io_mask, 5, form)
}

fn twy_launches(k: &CudaDeltaTreeWy, step: &Step) -> Vec<Launch> {
    let store = usize::from(k.keeping != Keeping::Peeks);
    let mut args = delta_args(&k.site, k.keeping, step, store);
    args.push(Arg::count(k.io_mask as usize));
    vec![Launch {
        args,
        shape: Shape::grid((k.blocks, 1), TWY_THREADS_DEF),
    }]
}

fn twy_commit(k: &CudaDeltaTreeWy) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaDeltaTreeWy { keeping, ..*k })
}

// Linear/chunked per-slot sites only, no parents, Compute::Bf16.
fn propose_site(tree: &Tree, at: T, port: &'static base::Port, erase: bool) -> Option<Vec<Draft>> {
    if tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let site = if erase {
        tree.site(at)?
    } else {
        ssm_to_delta(tree.site(at)?)
    };
    if (!erase && site.vector_decay) || site.householder != 1 {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;

    let mut io_mask = form_code(writable(tree.node(at).form))? << 10;
    for (i, &r) in site.reads.iter().enumerate() {
        io_mask |= form_code(tree.node(r).form)? << (i * 2);
    }
    // Leave pure-F32 delta sites to `cuda_delta_rows` (`cuda_delta_wy128`).
    if erase && io_mask == 0 {
        return None;
    }

    let (rows, plan) = (site.rows.most(), plan_target(tree, site.rows.most()));
    let (min_rows, min_slot_rows, max_rows, vd_prefer) = if erase {
        let c = Tune::at(&tree.knobs, plan);
        (
            c.min_rows(),
            c.min_slot_rows(),
            c.max_rows(),
            c.vd_prefer() != 0,
        )
    } else {
        let c = SsmWyTune::at(&tree.knobs, plan);
        (c.min_rows(), c.min_slot_rows(), c.max_rows(), false)
    };
    let tune = port.tune(&tree.knobs, &plan);
    check_twy_bounds(
        site.seqs,
        [site.heads, site.kv_heads, site.key_width, site.width],
        rows,
        [min_rows, max_rows],
    )?;
    let vtile = if !erase || tune.twy_wide() != 0 {
        SSD_VTILE
    } else {
        TWY_VTILE
    };
    let blocks = site
        .seqs
        .checked_mul(site.heads)?
        .checked_mul(site.width.div_ceil(vtile))?;
    let keeping = tree.keeping();
    let preferred = rows > DEC_FAST_MAX_ROWS
        || keeping == Keeping::Peeks
        || rows >= site.seqs.saturating_mul(min_slot_rows);
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let kernel = CudaDeltaTreeWy {
        site,
        keeping,
        io_mask,
        blocks,
        preferred,
        vd_prefer,
        tune,
        erase,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

fn propose_tree_wy(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    propose_site(tree, at, port, true).map(Ok)
}

fn propose_ssm_tree_wy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_site(tree, at, &PORT, false)
}

cuda_rule!("cuda_ssm_tree_wy", propose_ssm_tree_wy);
