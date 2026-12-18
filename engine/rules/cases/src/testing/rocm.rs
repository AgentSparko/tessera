//! ROCm test platforms, draws, runners and source helpers.

use super::gpu_runs;
use super::trellis::low;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_interp::Tensor;
use tessera_lower::form::Load;
use tessera_lower::{Device, Limits, Pins, Settings, Source, Weight};
use tessera_run::{Run, open};
use tessera_testkit::graphs::linear;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

/// Case tuples, several to a line.
#[macro_export]
macro_rules! cases {
    ($(($($x:expr),* $(,)?));* $(;)?) => { [$(($($x),*)),*] };
}

/// An RDNA 3.5 Strix Halo APU.
pub fn rdna3_platform() -> Platform {
    let limits = Limits {
        group_bytes: 64 * 1024,
        ..Limits::assumed()
    };
    Platform::new(Asked {
        backend: "rocm",
        arch: "gfx1151".into(),
        name: "AMD Strix Halo".into(),
        driver: String::new(),
        limits,
        units: 40,
        bandwidth: 256e9,
        integrated: true,
        memory: 112 << 30,
    })
}

/// An RDNA 4 discrete Radeon AI PRO R9700.
pub fn rdna4_platform() -> Platform {
    let mut p = rdna3_platform();
    (p.arch, p.name) = ("gfx1201".into(), "AMD Radeon AI PRO R9700".into());
    (p.units, p.bandwidth, p.integrated, p.memory) = (64, 644.1e9, false, 32 << 30);
    p
}

/// A default device on `plat` with `pins`.
pub fn dev_on(plat: &Platform, pins: Pins) -> Device {
    Device::default().on(plat.clone()).pinned(pins)
}

/// A guessed device on `plat` with `pins`.
pub fn guess_on(plat: Platform, pins: Pins) -> Device {
    Device::guess(&Settings::default()).on(plat).pinned(pins)
}

/// `n` draws of `bias + scale * noise`.
pub fn draw_vec(n: usize, scale: f32, bias: f32, rng: &mut Noise) -> Vec<f32> {
    (0..n).map(|_| bias + rng.draw() * scale).collect()
}

/// An f32 tensor of `draw_vec` values.
pub fn draw_f32(shape: Vec<usize>, scale: f32, bias: f32, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, draw_vec(n, scale, bias, rng))
}

/// The unpacked reference and upload of `vals` packed in `form`.
pub fn packed_ref(
    form: &'static dyn Load,
    shape: Vec<usize>,
    vals: &[f32],
) -> (Tensor, Option<Weight>) {
    let bytes = form.pack(vals);
    let ref_t = Tensor::f32(shape, form.unpack_all(&bytes));
    (ref_t, Some(Weight::Packed(form, bytes)))
}

/// Uploads `weights`, packed where `packed` holds an entry.
pub fn load_all(runner: &mut dyn Run, weights: &[Tensor], packed: &[Option<Weight>]) {
    for (i, w) in weights.iter().enumerate() {
        match packed.get(i).and_then(Option::as_ref) {
            Some(p) => runner.load_weight(i as u32, p).unwrap(),
            None => runner.load(i as u32, w.view()).unwrap(),
        }
    }
}

/// Runs `inputs` and checks the first output against `want`.
pub fn run_close(
    runner: &mut dyn Run,
    inputs: &[Tensor],
    want: &Tensor,
    [min_cos, max_diff]: [f32; 2],
    tag: &str,
) {
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let out = runner.run(&views).unwrap().remove(0);
    let got = out.view().to_f32().unwrap();
    let want = want.view().to_f32().unwrap();
    let (cos, diff) = (cosine_f32(&got, &want), max_abs_diff(&got, &want));
    println!("{tag} cos={cos:.6} max_abs={diff:.3e}");
    assert!(
        cos >= min_cos && diff < max_diff,
        "{tag}: cos={cos:.6} diff={diff:.3e}"
    );
}

/// The live ROCm run settings and platform, if any.
pub fn rocm_gpu_setup() -> Option<(Settings, Platform)> {
    if picked() != Some(Backend::Rocm) {
        return None;
    }
    let settings = gpu_runs(Backend::Rocm)?;
    let g = linear(&[Dim::bounded(Rows, 2048)], 64, 64);
    let probe = low(&g, 1, &Device::guess(&settings));
    Some((settings.clone(), open(probe, &settings).unwrap().platform()))
}

/// Entry and ROCm text of a fixed source.
pub fn fixed_rocm(src: Source) -> (&'static str, &'static str) {
    match src {
        Source::Fixed { entry, text } => (entry, text[Backend::Rocm]),
        Source::Made(_) => panic!("expected fixed ROCm source"),
    }
}
