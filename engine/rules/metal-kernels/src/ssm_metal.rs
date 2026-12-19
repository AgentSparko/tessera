//! Native Metal Mamba-2 selective state-space decode and scan rule.

use tessera_kernels::ssm::{self, DEC_MAX_ROWS, Mode, SsmBackend};
use tessera_lower::{Draft, Needs, Source, T, Tree};

crate::metal_module! {
    kernel = "ssm_metal",
    file = "ssm_metal/ssm_metal.metal",
    rule = "metal_ssm",
    check = propose,
    define = threads: MSM_SCAN_THREADS = 128,
}

tessera_lower::knob_table! {
    kernel "metal_ssm_rows" as MetalSsmTune;
    dec_max_rows = DEC_MAX_ROWS, knob 0..=16;
    one_row = 1, knob 0..=1;
    one_shift = 3, knob 1..=3;
}

#[derive(Clone, Copy, Debug, Hash)]
struct MetalTarget(base::Tune);

impl SsmBackend for MetalTarget {
    const NAME: &'static str = "metal_ssm_rows";
    const SMEM_128: usize = 8_352;
    const SMEM_64: usize = 4_256;

    fn needs(mode: Mode) -> Needs {
        Needs::metal(mode.threads(), Self::smem(mode))
    }

    fn source(self, mode: Mode) -> Source {
        let entry = match mode {
            Mode::One128(1) => "msm_one128_s1",
            Mode::One128(2) => "msm_one128_s2",
            Mode::One128(_) => "msm_one128_s3",
            Mode::Dec128 => "msm_dec128",
            Mode::Scan128 => "msm_scan128",
            Mode::Scan64 => "msm_scan64",
        };
        PORT.source(self.0, entry)
    }
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    ssm::propose(tree, at, |site, target| {
        let knobs = MetalSsmTune::at(&tree.knobs, target);
        let mode = Mode::pick(
            site,
            knobs.dec_max_rows(),
            knobs.one_row(),
            knobs.one_shift(),
        )?;
        Some((mode, MetalTarget(port.tune(&tree.knobs, &target))))
    })
}
