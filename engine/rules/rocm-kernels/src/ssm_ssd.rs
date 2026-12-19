//! Native RDNA 3/3.5/4 BF16 WMMA chunkwise Mamba-2 SSD prefill rule.

use tessera_device::{ROCM_LACKS, f32_only};
use tessera_graph::{DimName, Order};
use tessera_kernels::ssm::{
    accepts_form as ssm_accepts_form, launch_with as ssm_launch, match_site as match_ssm_site,
};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Step, T, Tree, load_key,
    sites,
};

const SSD_THREADS: usize = 256;
const SSD_VTILE: usize = 64;
const SSD_SMEM: usize = 31_424;
const SSD_MIN_ROWS: usize = 32;

tessera_kernel_registry::knob_table! {
    kernel "rocm_ssm_ssd" as SsmSsdTune;
    min_rows = SSD_MIN_ROWS, knob 4..=65536;
}

mod base {
    use tessera_lower::{Draft, T, Tree};

    tessera_kernel_registry::kernel_base! {
        kernel "ssm_ssd";
        abstract {}
        concrete {
            waves: RSM_SSD_WAVES = 0, knob 1..=16, unset;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &[]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        super::propose_ssm_ssd(tree, at, port).map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "ssm_ssd.cu",
    base = base,
    rule = "rocm_ssm_ssd",
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_ssm_ssd",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.head_dim],
    work = ssd_out(&self.site) * self.site.state_dim * 3,
    guess = GUESS * 0.125,
    accepts = ssd_accepts,
    emits = f32_only,
    needs = ssd_needs(),
    order = Order::PerConfig,
    source = PORT.source(self.tune, "rocm_ssm_ssd_128"),
    launches = ssd_launches,
    commit = ssd_commit,
    load = ssd_load,
    load_key = ssd_load_key(self),
    no_spare,
)]
struct RocmSsmSsd {
    site: sites::Ssm,
    keeping: Keeping,
    tune: base::Tune,
}

fn ssd_out(s: &sites::Ssm) -> usize {
    s.rows.most() * s.heads * s.head_dim
}

fn ssd_needs() -> Needs {
    Needs {
        lanes: 32,
        group_bytes: SSD_SMEM,
        group_threads: SSD_THREADS,
        tile: true,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn ssd_load_key(k: &RocmSsmSsd) -> u64 {
    let s = &k.site;
    load_key((
        s.rows,
        [s.seqs, s.heads, s.groups, s.state_dim, s.head_dim],
        k.keeping as u8,
        k.tune,
    ))
}

fn ssd_load(k: &RocmSsmSsd, _: usize) -> Option<Load> {
    let s = &k.site;
    let rows = s.rows.most().max(1);
    let v_tiles = s.head_dim.div_ceil(SSD_VTILE);
    // Idle slot blocks exit immediately during single-sequence prefill.
    let state_b = (s.heads * s.state_dim * s.head_dim * 4) as f64;
    let xo_b = (rows * s.heads * s.head_dim * 4) as f64;
    let bc_b = (rows * (s.groups * s.state_dim * 8 + s.heads * 8)) as f64;
    Some(Load {
        threads: s.heads * v_tiles * SSD_THREADS,
        group: SSD_THREADS,
        trips: rows.div_ceil(32) as f64,
        trip: Ops {
            bf16_flops: 5_632.0,
            float: 48.0,
            special: 32.0 / SSD_THREADS as f64,
            ..Ops::default()
        },
        reads: vec![state_b + xo_b, bc_b],
        written: if k.keeping == Keeping::Peeks {
            xo_b
        } else {
            state_b + xo_b
        },
        flight: 64.0,
        group_bytes: SSD_SMEM as f64,
    })
}

fn ssd_accepts(_: &RocmSsmSsd, input: usize, form: &dyn Stored) -> bool {
    ssm_accepts_form(input, form)
}

fn ssd_launches(k: &RocmSsmSsd, step: &Step) -> Vec<Launch> {
    let s = &k.site;
    let blocks = s.seqs * s.heads * s.head_dim.div_ceil(SSD_VTILE);
    ssm_launch(s, k.keeping, step, blocks, SSD_THREADS)
}

fn ssd_commit(k: &RocmSsmSsd) -> Option<KernelRef> {
    k.keeping.twin(|keeping| RocmSsmSsd { keeping, ..*k })
}

fn propose_ssm_ssd(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let (s, reads) = match_ssm_site(tree, at)?;
    if s.state_dim != 128 {
        return None;
    }
    let target = Target {
        rows: tree.size(DimName::Rows).unwrap_or(s.rows.most() as u64),
        chip: &tree.chip,
    };
    let min_rows = SsmSsdTune::at(&tree.knobs, target).min_rows();
    if s.rows.most() < min_rows {
        return None;
    }
    let kernel = RocmSsmSsd {
        site: s,
        keeping: tree.keeping(),
        tune: port.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(kernel, reads, ssd_out(&s))])
}
