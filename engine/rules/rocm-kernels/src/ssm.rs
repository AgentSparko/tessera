//! Native ROCm wave32 Mamba-2 selective state-space recurrence rule.

use tessera_device::{Backend, f32_only, needs};
use tessera_graph::{DimName, Order};
use tessera_kernels::ssm::{self, DEC_MAX_ROWS, Mode, SsmBackend};
use tessera_lower::module::Target;
use tessera_lower::{Draft, GUESS, Kernel, Needs, Source, T, Tree, load_key};

const GN_SMALL_GROUPS: usize = 256;

tessera_kernel_registry::knob_table! {
    kernel "rocm_ssm_rows" as SsmTune;
    dec_max_rows = DEC_MAX_ROWS, knob 0..=16;
    one_row = 1, knob 0..=1;
}

mod base {
    use tessera_lower::{Draft, T, Tree};

    tessera_kernel_registry::kernel_base! {
        kernel "ssm";
        abstract {}
        concrete {
            threads: RSM_THREADS = 128;
            one_shift: RSM_ONE_SHIFT = 2, knob 1..=3;
            one_waves: RSM_ONE_WAVES = 0, knob 1..=7, unset;
            dec_waves: RSM_DEC_WAVES = 0, knob 1..=7, unset;
            chunk_waves: RSM_CHUNK_WAVES = 0, knob 1..=7, unset;
            gn_waves: RSM_GN_WAVES = 0, knob 1..=16, unset;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["threads", "one_shift"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        super::propose_ssm(tree, at, port)
            .or_else(|| super::propose_gate_norm(tree, at, port))
            .map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "ssm.cu",
    base = base,
    rule = "rocm_ssm",
}

#[derive(Clone, Copy, Debug, Hash)]
struct RocmTarget(base::Tune);

impl SsmBackend for RocmTarget {
    const NAME: &'static str = "rocm_ssm_rows";
    const SMEM_128: usize = 16_672;
    const SMEM_64: usize = 8_480;

    fn needs(mode: Mode) -> Needs {
        needs(Backend::Rocm, Self::smem(mode), mode.threads())
    }

    fn source(self, mode: Mode) -> Source {
        let entry = match mode {
            Mode::One128(_) => "rocm_ssm_one128",
            Mode::Dec128 => "rocm_ssm_dec128",
            Mode::Scan128 => "rocm_ssm_128",
            Mode::Scan64 => "rocm_ssm_64",
        };
        PORT.source(self.0, entry)
    }
}

fn propose_ssm(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    ssm::propose(tree, at, |site, target| {
        let st = SsmTune::at(&tree.knobs, target);
        let tune = port.tune(&tree.knobs, &target);
        let mode = Mode::pick(site, st.dec_max_rows(), st.one_row(), tune.one_shift())?;
        Some((mode, RocmTarget(tune)))
    })
}

/// Zero-SMEM wave32 fused grouped norm-after-gate with optional D skip.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_ssm_gate_norm",
    sizes = [self.spec.rows, self.spec.groups, self.spec.width, usize::from(self.spec.has_d)],
    work = self.spec.elem_count(),
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    accepts = self.spec.accepts(input, form),
    emits = f32_only,
    needs = needs(Backend::Rocm, 0, self.warps * 32),
    source = PORT.source(self.tune, if self.warps == 1 { "rocm_ssm_gn_w1" } else { "rocm_ssm_gn_w4" }),
    launches = vec![self.spec.launch(step, self.warps)],
    load = Some(self.spec.load(self.warps)),
    load_key = load_key((self.spec.load_key_bits(self.warps), self.tune)),
)]
struct RocmSsmGateNorm {
    spec: tessera_composites::gate_norm::PostGateNorm,
    warps: usize,
    tune: base::Tune,
}

fn propose_gate_norm(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let spec: tessera_composites::gate_norm::PostGateNorm = tree.site(at)?;
    let warps = if spec.groups_total() <= GN_SMALL_GROUPS {
        1
    } else {
        4
    };
    let target = Target {
        rows: tree.size(DimName::Rows).unwrap_or(spec.rows as u64),
        chip: &tree.chip,
    };
    let kernel = RocmSsmGateNorm {
        spec,
        warps,
        tune: port.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(
        kernel,
        spec.read_slice().iter().copied(),
        spec.elem_count(),
    )])
}
