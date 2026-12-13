//! Coalesced CUDA, ROCm, and Metal depthwise 2D convolution rules.

use tessera_device::{Backend, needs};
use tessera_graph::Order;
use tessera_linear::io::{THREADS, cuda_needs};
use tessera_linear::{DwSpec, dwconv_spec};
use tessera_lower::{Draft, Kernel, Shape, Source, T, Tree, load_key};

const DWCONV_CU: &str = include_str!("dwconv.cu");
const DWCONV_METAL: &str = include_str!("dwconv.metal");
const METAL_LACKS: &[Backend] = Backend::Metal.others();

tessera_device::device_module!(
    dwconv_cuda_src,
    dwconv_cuda_with = Cuda("dwconv_cuda.kernel", DWCONV_CU, &[])
);
tessera_device::device_module!(dwconv_rocm_src = Rocm("dwconv_rocm.kernel", DWCONV_CU, &[]));

/// Fused GPU depthwise conv over gathered neighbours.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = dwconv_name(self.backend),
    sizes = [self.spec.batch * self.spec.pixels, self.spec.channels, self.spec.taps],
    work = self.spec.total() * self.spec.taps,
    accepts = self.spec.accepts(input, form),
    emits = form.name() == self.spec.out_form().name(),
    needs = dwconv_needs(self.backend),
    order = Order::PerConfig,
    source = dwconv_source(self.backend),
    launches = self.spec.launches(step, THREADS),
    shape = Shape::grid((self.spec.total().div_ceil(THREADS), 1), THREADS),
    load = self.spec.load(THREADS),
    load_key = load_key((self.backend, self.spec.key())),
    unproven,
)]
struct DeviceDwConv {
    spec: DwSpec,
    backend: Backend,
}

fn dwconv_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Metal => "dwconv_metal",
        Backend::Rocm => "rocm_dwconv",
        _ => "fast_dwconv_cuda",
    }
}

fn dwconv_needs(backend: Backend) -> tessera_lower::Needs {
    match backend {
        Backend::Cuda => cuda_needs(0),
        Backend::Metal => tessera_lower::Needs::metal(THREADS, 0),
        _ => needs(backend, 0, THREADS),
    }
}

fn dwconv_source(backend: Backend) -> Source {
    match backend {
        Backend::Metal => Source::only(Backend::Metal, DWCONV_METAL, "dwconv_metal"),
        Backend::Rocm => Source::only(Backend::Rocm, dwconv_rocm_src(), "tessera_dwconv"),
        _ => dwconv_cuda_with("tessera_dwconv", []),
    }
}

fn propose(backend: Backend, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (spec, reads) = dwconv_spec(tree, at)?;
    let k = DeviceDwConv { spec, backend };
    Some(vec![Draft::new(k, reads, spec.total())])
}

fn propose_cuda(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(Backend::Cuda, tree, at)
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(Backend::Rocm, tree, at)
}

fn propose_metal(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(Backend::Metal, tree, at)
}

tessera_device::cuda_rule!("fast_dwconv_cuda", propose_cuda);
tessera_device::rocm_rule!("rocm_dwconv", propose_rocm);
tessera_device::device_rule!(METAL_LACKS, "dwconv_metal", propose_metal);
